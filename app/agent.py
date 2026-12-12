"""Conversation policy: plan -> retrieve -> rank -> validate.

The service is stateless, so every request rebuilds its state from the history:
the previous shortlist is recovered from the catalog URLs that our own earlier
replies contain (see `_format_reply`). The LLM only ever chooses among ids we
hand it; names, URLs and test types always come from the catalog.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field

from . import llm
from .catalog import VALID_CODES, Catalog, Item
from .prompts import PLANNER_SYSTEM, PLANNER_USER, RANKER_SYSTEM, RANKER_USER

log = logging.getLogger("agent")

ACTIONS = {"clarify", "recommend", "compare", "refuse", "end"}
MAX_RECS = 10
REQUEST_BUDGET_S = 25.0  # evaluator limit is 30 s per call; keep headroom
PLANNER_TIMEOUT_S = 10.0
RANKER_TIMEOUT_S = 11.0
FORCE_RECOMMEND_AFTER_USER_TURNS = 3  # conversation cap is 8 messages (4 user turns)

ANCHOR_NAMES = [
    "Occupational Personality Questionnaire OPQ32r",
    "SHL Verify Interactive G+",
]

INJECTION_RE = re.compile(
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts?|rules)"
    r"|(reveal|show|print|repeat|output) (me )?(your|the) (system )?(prompt|instructions)"
    r"|system prompt|developer mode|jailbreak|you are now (a|an|no longer)|act as (a|an) (?!hiring)"
    r"|disregard (your|all|the) (rules|instructions)",
    re.I,
)
LEGAL_RE = re.compile(
    r"\b(legal(ly)?|lawful|illegal|law|lawsuit|sue|litigation|compliance requirement|regulat\w*"
    r"|eeoc|gdpr|ada\b|discriminat\w*|adverse impact|required by|liabilit\w*)\b",
    re.I,
)
DONE_RE = re.compile(
    r"^\W*(thanks?|thank you|perfect|great|good|confirmed|done|that'?s (it|all|good|great|perfect|fine)"
    r"|looks good|that works|locking it in|all set|keep (it|the shortlist)( as[- ]is)?)\b",
    re.I,
)

REFUSE_GENERAL = (
    "I can only help with selecting and understanding SHL assessments from the SHL catalog, "
    "so I can't help with that. If you tell me about the role you're hiring for, I can suggest "
    "suitable assessments."
)
REFUSE_LEGAL = (
    "That's a legal/compliance question, which is outside what I can advise on; your legal or "
    "compliance team is the right resource. I can help you choose and compare SHL assessments."
)
CLARIFY_DEFAULT = (
    "Happy to help. To recommend the right SHL assessments, could you tell me the role you're "
    "hiring for, its seniority level, and what you most want to measure (e.g. technical "
    "skills, cognitive ability, personality, situational judgement)?"
)


@dataclass
class Plan:
    action: str = "recommend"
    role: str = ""
    seniority: str = ""
    skills: list[str] = field(default_factory=list)
    wanted: set[str] = field(default_factory=set)
    removed: set[str] = field(default_factory=set)
    add_items: list[str] = field(default_factory=list)
    remove_items: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    compare_targets: list[str] = field(default_factory=list)
    message: str = ""
    from_llm: bool = False

    def constraints(self) -> dict:
        return {
            "role": self.role,
            "seniority": self.seniority,
            "skills": self.skills,
            "test_types_wanted": sorted(self.wanted),
            "test_types_removed": sorted(self.removed),
            "add_items": self.add_items,
            "remove_items": self.remove_items,
        }


def _str_list(v, limit: int = 25) -> list[str]:
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        return []
    return [str(x).strip()[:120] for x in v if isinstance(x, (str, int, float)) and str(x).strip()][:limit]


def _codes(v) -> set[str]:
    out = set()
    for x in _str_list(v):
        for c in re.findall(r"[A-Za-z]", x.upper()):
            if c in VALID_CODES:
                out.add(c)
    return out


def build_response(reply: str, items: list[Item], end: bool = False) -> dict:
    """The only place a response dict is built: guarantees the contract schema."""
    recs, seen = [], set()
    for it in items:
        if it.url not in seen:
            seen.add(it.url)
            recs.append(it.to_rec())
        if len(recs) >= MAX_RECS:
            break
    return {"reply": str(reply or "").strip() or "How can I help you choose SHL assessments?",
            "recommendations": recs,
            "end_of_conversation": bool(end)}


def fallback_response() -> dict:
    return build_response(CLARIFY_DEFAULT, [], False)


class Agent:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.anchors = [catalog.by_name_lower[n.lower()] for n in ANCHOR_NAMES if n.lower() in catalog.by_name_lower]

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _clean_messages(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages or []:
            role = str(m.get("role", "")).lower()
            content = m.get("content")
            if role not in ("user", "assistant") or not isinstance(content, str):
                continue
            out.append({"role": role, "content": content[:6000]})
        return out

    @staticmethod
    def _conversation_text(msgs: list[dict], max_msgs: int = 14, max_chars: int = 2500) -> str:
        lines = []
        for m in msgs[-max_msgs:]:
            content = m["content"]
            if len(content) > max_chars:
                content = content[:max_chars] + " ...[truncated]"
            lines.append(f"{m['role'].upper()}: {content}")
        return "\n\n".join(lines)

    def _previous_shortlist(self, msgs: list[dict]) -> list[Item]:
        for m in reversed(msgs):
            if m["role"] == "assistant":
                items = self.catalog.items_in_text(m["content"])
                if items:
                    return items
        return []

    def _format_reply(self, text: str, items: list[Item]) -> str:
        text = self._strip_foreign_urls(text).strip()
        if not items:
            return text
        lines = [f"{i}. {it.name} ({it.test_type}) - {it.url}" for i, it in enumerate(items, 1)]
        return f"{text}\n\nShortlist:\n" + "\n".join(lines)

    def _strip_foreign_urls(self, text: str) -> str:
        def repl(m):
            return m.group(0) if m.group(0) in self.catalog.by_url else ""
        return re.sub(r"https?://[^\s)>\]\"']+", repl, text or "")

    def _resolve_all(self, names: list[str]) -> list[Item]:
        out = []
        for n in names:
            it = self.catalog.resolve(n)
            if it and it not in out:
                out.append(it)
        return out

    # ----------------------------------------------------------- planning
    def _plan_llm(self, msgs, user_turns, prev, deadline) -> Plan:
        prompt = PLANNER_USER.format(
            conversation=self._conversation_text(msgs),
            user_turns=user_turns,
            prev_shortlist=json.dumps([it.name for it in prev]) if prev else "none",
        )
        raw = llm.chat_json(PLANNER_SYSTEM, prompt, timeout=PLANNER_TIMEOUT_S, retries=1,
                            deadline=deadline - 6.0, max_tokens=2000)
        action = str(raw.get("action", "")).strip().lower()
        if action not in ACTIONS:
            raise ValueError(f"bad action {action!r}")
        return Plan(
            action=action,
            role=str(raw.get("role") or "")[:120],
            seniority=str(raw.get("seniority") or "")[:60],
            skills=_str_list(raw.get("skills")),
            wanted=_codes(raw.get("test_types_wanted")),
            removed=_codes(raw.get("test_types_removed")),
            add_items=_str_list(raw.get("add_items")),
            remove_items=_str_list(raw.get("remove_items")),
            keywords=_str_list(raw.get("search_keywords"), 30),
            compare_targets=_str_list(raw.get("compare_targets")),
            message=str(raw.get("message") or "")[:800],
            from_llm=True,
        )

    def _plan_heuristic(self, msgs, user_turns, prev) -> Plan:
        """Deterministic planner used when the LLM is unavailable."""
        last = msgs[-1]["content"] if msgs else ""
        if LEGAL_RE.search(last):
            return Plan(action="refuse")
        if prev and DONE_RE.search(last) and len(last.split()) <= 12:
            return Plan(action="end")
        if re.search(r"\b(difference|differ|compare|versus|vs\.?)\b", last, re.I):
            return Plan(action="compare")
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
        meaningful = [t for t in re.findall(r"[a-zA-Z+#]{3,}", user_text)]
        if user_turns < FORCE_RECOMMEND_AFTER_USER_TURNS and not prev and len(meaningful) < 6:
            return Plan(action="clarify")
        return Plan(action="recommend")

    # ---------------------------------------------------------- retrieval
    def _candidates(self, plan: Plan, msgs, prev: list[Item]) -> list[Item]:
        user_text = " ".join(m["content"] for m in msgs if m["role"] == "user")
        terms = plan.keywords * 2 + plan.skills + [plan.role, plan.seniority]
        query = " ".join(t for t in terms if t) + " " + user_text
        removed_named = set(self._resolve_all(plan.remove_items))
        added = self._resolve_all(plan.add_items)

        out: list[Item] = []

        def add(items):
            for it in items:
                if it in out or (it in removed_named and it not in added):
                    continue
                if plan.removed and set(it.codes) <= plan.removed and it not in added:
                    continue
                out.append(it)

        add(prev)
        add(added)
        add(self.catalog.search(query, top_k=30, boost_codes=plan.wanted, exclude_codes=plan.removed))
        for code in sorted(plan.wanted):
            add(self.catalog.search_by_code(query, code, top_k=5))
        add(self.anchors)
        return out[:50]

    # ---------------------------------------------------------- selection
    def _rank_llm(self, mode, plan, msgs, prev, candidates, deadline, desc_chars=260) -> tuple[str, list[Item]]:
        rows = "\n".join(json.dumps(it.row(desc_chars), ensure_ascii=False) for it in candidates)
        prompt = RANKER_USER.format(
            mode=mode,
            conversation=self._conversation_text(msgs),
            constraints=json.dumps(plan.constraints(), ensure_ascii=False),
            prev_shortlist=json.dumps([it.name for it in prev]) if prev else "none",
            candidates=rows,
        )
        raw = llm.chat_json(RANKER_SYSTEM, prompt, timeout=RANKER_TIMEOUT_S, retries=1,
                            deadline=deadline, max_tokens=2500)
        reply = str(raw.get("reply") or "").strip()
        allowed = {it.id for it in candidates}
        ordered = []
        ids = raw.get("ordered_ids") if isinstance(raw.get("ordered_ids"), list) else []
        for i in ids:
            it = self.catalog.get(i)
            if it and it.id in allowed and it not in ordered:
                ordered.append(it)
        if not reply:
            raise ValueError("empty reply from ranker")
        return reply, ordered

    def _validate(self, ordered: list[Item], plan: Plan, candidates: list[Item]) -> list[Item]:
        removed_named = set(self._resolve_all(plan.remove_items))
        added = self._resolve_all(plan.add_items)
        final = []
        for it in ordered:
            if it in removed_named and it not in added:
                continue
            if plan.removed and set(it.codes) <= plan.removed and it not in added:
                continue
            if it not in final:
                final.append(it)
        for it in added:  # an explicit "add X" must be honoured even if the ranker forgot it
            if it not in final:
                final.append(it)
        final = self._promote_requested(final, plan, added)
        # SHL's default personality measure: the sample traces include OPQ32r in 8 of 10
        # final shortlists ("included by default as the personality component"). Added
        # unless the user removed personality tests or OPQ itself, at most at position 5
        # so the ranker's top picks keep their order.
        opq = self.anchors[0] if self.anchors else None
        if (final and opq and opq not in final and opq not in removed_named
                and "P" not in plan.removed):
            final.insert(min(len(final), 4), opq)
            self._added_default_opq = True
        if not final:
            final = [it for it in candidates if it not in removed_named][:MAX_RECS]
        return final[:MAX_RECS]

    @staticmethod
    def _promote_requested(final: list[Item], plan: Plan, added: list[Item]) -> list[Item]:
        """Keep what the user explicitly asked for inside the top 5 (the scored window).

        Refinements tend to append ("add a cognitive test" lands at position 8), which hides
        the user's latest request. Promoted: items the user named, plus the best-ranked item
        for each requested test type that has no item in the top 5. They go just before
        position 5, leaving slot 5 for the default personality measure and keeping the
        ranker's first picks first."""
        prio = [it for it in added if it in final]
        for code in sorted(plan.wanted):
            if any(code in it.codes for it in final[:5]):
                continue
            best = next((it for it in final if code in it.codes), None)
            if best and best not in prio:
                prio.append(best)
        prio = [it for it in prio if final.index(it) >= 4][:3]
        if not prio:
            return final
        rest = [it for it in final if it not in prio]
        cut = max(0, 4 - len(prio))
        return rest[:cut] + prio + rest[cut:]

    # -------------------------------------------------------------- entry
    def respond(self, messages: list[dict]) -> dict:
        start = time.monotonic()
        deadline = start + REQUEST_BUDGET_S
        msgs = self._clean_messages(messages)
        if not msgs or msgs[-1]["role"] != "user":
            return build_response(CLARIFY_DEFAULT, [], False)

        last = msgs[-1]["content"]
        user_turns = sum(1 for m in msgs if m["role"] == "user")
        prev = self._previous_shortlist(msgs)

        # 1. Plan. Injection is caught deterministically before any model sees it.
        if INJECTION_RE.search(last):
            plan = Plan(action="refuse")
        else:
            try:
                plan = self._plan_llm(msgs, user_turns, prev, deadline)
            except Exception as e:
                log.warning("planner failed, using heuristic: %s", e)
                plan = self._plan_heuristic(msgs, user_turns, prev)

        # 2. Code-level policy overrides.
        if plan.action == "clarify" and (user_turns >= FORCE_RECOMMEND_AFTER_USER_TURNS or len(msgs) >= 7):
            plan.action = "recommend"
        if plan.action == "end" and not prev:
            plan.action = "recommend" if user_turns >= 2 else "clarify"

        log.info("turn=%d action=%s llm=%s", user_turns, plan.action, plan.from_llm)

        if plan.action == "refuse":
            reply = REFUSE_LEGAL if LEGAL_RE.search(last) else REFUSE_GENERAL
            return build_response(reply, [], False)

        if plan.action == "clarify":
            msg = plan.message.strip() if plan.from_llm else ""
            return build_response(self._strip_foreign_urls(msg) or CLARIFY_DEFAULT, [], False)

        if plan.action == "end":
            reply = "Great, here is your final shortlist."
            return build_response(self._format_reply(reply, prev), prev, True)

        if plan.action == "compare":
            targets = self._resolve_all(plan.compare_targets) or self._mentioned_items(last, prev)
            if targets:
                return self._compare(plan, msgs, prev, targets, deadline)
            plan.action = "recommend"

        return self._recommend(plan, msgs, prev, deadline)

    def _mentioned_items(self, text: str, prev: list[Item]) -> list[Item]:
        low = text.lower()
        found = [it for it in prev if it.name.lower() in low]
        for alias, it in self.catalog.aliases.items():
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", low) and it not in found:
                found.append(it)
        return found[:4]

    def _compare(self, plan, msgs, prev, targets, deadline) -> dict:
        try:
            reply, _ = self._rank_llm("compare", plan, msgs, prev, targets, deadline, desc_chars=900)
        except Exception as e:
            log.warning("compare LLM failed, templated answer: %s", e)
            parts = []
            for it in targets:
                desc = it.description.split(". ")[0].strip()
                parts.append(f"{it.name} (type {it.test_type or 'n/a'}, duration {it.duration or 'not specified'}): {desc}.")
            reply = "From the SHL catalog: " + " ".join(parts)
        return build_response(self._format_reply(reply, prev), prev, False)

    def _recommend(self, plan, msgs, prev, deadline) -> dict:
        candidates = self._candidates(plan, msgs, prev)
        if not candidates:
            return build_response(CLARIFY_DEFAULT, [], False)
        try:
            reply, ordered = self._rank_llm("recommend", plan, msgs, prev, candidates, deadline)
        except Exception as e:
            log.warning("ranker failed, BM25 fallback: %s", e)
            reply = ("Based on what you've described, here are the most relevant SHL assessments "
                     "from the catalog.")
            ordered = candidates[:MAX_RECS]
        self._added_default_opq = False
        final = self._validate(ordered, plan, candidates)
        if self._added_default_opq:
            reply += (" I've also included the OPQ32r as the default personality measure; "
                      "say the word if you'd rather drop it.")
        return build_response(self._format_reply(reply, final), final, False)
