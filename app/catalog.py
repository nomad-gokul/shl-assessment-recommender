"""Catalog loading, BM25 retrieval and fuzzy name resolution.

The catalog is small (~380 items), so everything lives in memory and is built
at startup in well under a second. No network calls happen here, which keeps
/health independent of the LLM endpoint.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz, process
from rapidfuzz.utils import default_process

CATALOG_PATH = Path(__file__).resolve().parent.parent / "data" / "shl_product_catalog.json"

# CONTRACT.md: test type letter <- catalog `keys` value.
KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}
VALID_CODES = set(KEY_TO_CODE.values())

# Short names people use in conversation that neither BM25 nor fuzzy matching
# resolves reliably. Values are exact catalog names.
MANUAL_ALIASES = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "mq": "Motivation Questionnaire MQM5",
    "mqm5": "Motivation Questionnaire MQM5",
    "g+": "SHL Verify Interactive G+",
    "verify g+": "SHL Verify Interactive G+",
    "verify interactive g+": "SHL Verify Interactive G+",
    "ucr": "OPQ Universal Competency Report 2.0",
    "ucf": "OPQ Universal Competency Report 2.0",
    "svar": "SVAR - Spoken English (US) (New)",
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "for", "to", "in", "on", "with", "is", "are",
    "be", "we", "our", "i", "you", "it", "this", "that", "who", "will", "as", "at",
    "by", "from", "their", "they", "need", "needs", "want", "looking", "hiring", "hire",
    "role", "candidates", "candidate", "assessment", "assessments", "test", "tests",
    "new", "can", "should", "what", "which", "some", "also", "please", "use",
}

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.]*")


def _name_score(query: str, name: str, **kwargs) -> float:
    """Blend of token-set overlap (all query words present) and WRatio (overall
    similarity) so "Verify Numerical" prefers the numerical test over another
    Verify test that merely shares the brand word."""
    q, n = default_process(query), default_process(name)
    return 0.6 * fuzz.token_set_ratio(q, n) + 0.4 * fuzz.WRatio(q, n)


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN_RE.findall((text or "").lower()):
        tok = tok.rstrip(".")
        if tok and tok not in STOPWORDS:
            tokens.append(tok)
    return tokens


@dataclass(eq=False)  # items are singletons: identity equality, hashable
class Item:
    id: int
    name: str
    url: str
    description: str
    keys: list[str]
    job_levels: list[str]
    languages: list[str]
    duration: str
    codes: list[str] = field(default_factory=list)

    @property
    def test_type(self) -> str:
        return ", ".join(self.codes)

    def to_rec(self) -> dict:
        return {"name": self.name, "url": self.url, "test_type": self.test_type}

    def row(self, desc_chars: int = 260) -> dict:
        """Compact representation handed to the LLM."""
        desc = self.description.strip()
        if len(desc) > desc_chars:
            desc = desc[:desc_chars].rsplit(" ", 1)[0] + "..."
        return {
            "id": self.id,
            "name": self.name,
            "test_type": self.test_type,
            "keys": self.keys,
            "job_levels": self.job_levels,
            "duration": self.duration or "n/a",
            "languages": self.languages[:6] + ([f"+{len(self.languages) - 6} more"] if len(self.languages) > 6 else []),
            "description": desc,
        }


class Catalog:
    def __init__(self, path: Path = CATALOG_PATH):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        self.items: list[Item] = []
        seen_urls = set()
        for rec in raw:
            url = (rec.get("link") or "").strip()
            name = (rec.get("name") or "").strip()
            if not url or not name or url in seen_urls:
                continue
            seen_urls.add(url)
            keys = [k for k in rec.get("keys") or [] if isinstance(k, str)]
            codes = sorted({KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE})
            self.items.append(Item(
                id=len(self.items),
                name=name,
                url=url,
                description=rec.get("description") or "",
                keys=keys,
                job_levels=rec.get("job_levels") or [],
                languages=rec.get("languages") or [],
                duration=(rec.get("duration") or "").strip(),
                codes=codes,
            ))
        self.by_url = {it.url: it for it in self.items}
        self.by_name_lower = {it.name.lower(): it for it in self.items}
        self._build_bm25()
        self._build_aliases()

    # ------------------------------------------------------------------ BM25
    def _doc_text(self, it: Item) -> str:
        # Name is repeated so that a technology named in the title (e.g. "Docker")
        # outranks items that only mention it in passing.
        return " ".join([
            it.name, it.name, it.name,
            it.description,
            " ".join(it.keys),
            " ".join(it.job_levels),
        ])

    def _build_bm25(self) -> None:
        corpus = [tokenize(self._doc_text(it)) for it in self.items]
        self.bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        top_k: int = 30,
        boost_codes: set[str] | None = None,
        exclude_codes: set[str] | None = None,
    ) -> list[Item]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        max_score = max(scores) if len(scores) else 0.0
        if max_score <= 0:
            return []
        boost_codes = boost_codes or set()
        exclude_codes = exclude_codes or set()
        ranked = []
        for it, s in zip(self.items, scores):
            if exclude_codes and set(it.codes) and set(it.codes) <= exclude_codes:
                continue
            if boost_codes and boost_codes & set(it.codes):
                s += 0.25 * max_score
            if s > 0:
                ranked.append((s, it))
        ranked.sort(key=lambda p: -p[0])
        return [it for _, it in ranked[:top_k]]

    def search_by_code(self, query: str, code: str, top_k: int = 5) -> list[Item]:
        """Best BM25 matches restricted to one test type (falls back to catalog order)."""
        hits = [it for it in self.search(query, top_k=len(self.items)) if code in it.codes]
        if len(hits) < top_k:
            extra = [it for it in self.items if code in it.codes and it not in hits]
            hits += extra
        return hits[:top_k]

    # --------------------------------------------------------- name lookup
    def _build_aliases(self) -> None:
        aliases: dict[str, Item] = {}
        for it in self.items:
            # Parenthesised acronyms in names, e.g. "(DSI)", "(AWS)".
            for m in re.findall(r"\(([A-Za-z0-9+ ]{2,12})\)", it.name):
                key = m.strip().lower()
                if key not in {"new", "general"}:
                    aliases.setdefault(key, it)
        for alias, name in MANUAL_ALIASES.items():
            it = self.by_name_lower.get(name.lower())
            if it:
                aliases[alias] = it
        self.aliases = aliases
        self._names = [it.name for it in self.items]

    def resolve(self, text: str, cutoff: int = 82) -> Item | None:
        """Map a user-supplied product name/acronym to one catalog item."""
        if not text:
            return None
        key = text.strip().lower()
        if key in self.by_name_lower:
            return self.by_name_lower[key]
        if key in self.aliases:
            return self.aliases[key]
        strong = process.extractOne(text, self._names, scorer=_name_score, score_cutoff=92)
        if strong:
            return self.items[strong[2]]
        # Acronym embedded in a longer phrase, e.g. "the OPQ questionnaire".
        for tok in re.findall(r"[a-z0-9+]+", key):
            if tok in self.aliases and len(tok) >= 2:
                return self.aliases[tok]
        match = process.extractOne(text, self._names, scorer=_name_score, score_cutoff=cutoff)
        if match:
            return self.items[match[2]]
        return None

    def items_in_text(self, text: str) -> list[Item]:
        """Catalog items whose URL appears in text, in order of appearance."""
        found: list[Item] = []
        for url in re.findall(r"https://www\.shl\.com/[^\s)>\]\"']+", text or ""):
            it = self.by_url.get(url) or self.by_url.get(url.rstrip(".,;"))
            if it and it not in found:
                found.append(it)
        return found

    def get(self, item_id) -> Item | None:
        try:
            i = int(item_id)
        except (TypeError, ValueError):
            return None
        if 0 <= i < len(self.items):
            return self.items[i]
        return None
