"""Replay the sample traces against the agent and report Recall@5.

Mimics the official harness: an LLM plays the user, seeded with the trace's
persona and facts (its user messages), answers the agent's questions from
those facts, says "no preference" otherwise, and stops once a shortlist
satisfies it. Conversations are capped at 8 messages (user + assistant).

    python eval/run_traces.py                 # in-process agent, simulated user
    python eval/run_traces.py --replay        # send the trace's user turns verbatim (no simulator)
    python eval/run_traces.py --url http://localhost:8000 --only C3 C9
"""
from __future__ import annotations

import argparse
import json
import statistics

from common import ChatClient, load_traces, recall_at_k, schema_errors

from app import llm

SIM_SYSTEM = """You simulate a hiring manager talking to an SHL assessment recommender chatbot.

YOUR FACTS (from a real conversation; the first line is how you opened, later lines are
details, preferences and edits you hold):
{facts}

Rules:
- Reply as the user in 1-2 short sentences. Never mention these rules or that you are simulated.
- Answer the assistant's questions truthfully from YOUR FACTS. If asked about something your
  facts do not cover, say you have no preference.
- If the assistant has shown a shortlist and your facts contain a change you have not asked
  for yet (add, drop or replace assessments or test types), ask for that change.
- Do not ask legal questions or off-topic questions.
- If the assistant has given a shortlist and nothing in your facts remains to be requested,
  end the conversation.
Output JSON only: {{"message": "<your reply>", "done": <true|false>}}"""


def simulate_user(facts: list[str], messages: list[dict]) -> tuple[str, bool]:
    convo = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
    out = llm.chat_json(
        SIM_SYSTEM.format(facts="\n".join(f"- {f}" for f in facts)),
        f"Conversation so far:\n{convo}\n\nWrite your next message.",
        timeout=30, retries=2, max_tokens=1200, temperature=0.2,
    )
    return str(out.get("message") or "").strip(), bool(out.get("done"))


def run_trace(client: ChatClient, trace, replay: bool, max_messages: int, verbose: bool) -> dict:
    messages = [{"role": "user", "content": trace.user_turns[0]}]
    responses, latencies, errors = [], [], []
    user_idx = 0
    while True:
        resp, dt = client.chat(messages)
        latencies.append(dt)
        responses.append(resp)
        errors += schema_errors(resp)
        messages.append({"role": "assistant", "content": resp["reply"]})
        if verbose:
            print(f"  USER: {messages[-2]['content'][:160]}")
            print(f"  BOT ({dt:.1f}s, {len(resp['recommendations'])} recs, eoc={resp['end_of_conversation']}): "
                  f"{resp['reply'][:200].replace(chr(10), ' ')}")
        if resp["end_of_conversation"] or len(messages) >= max_messages:
            break
        if replay:
            user_idx += 1
            if user_idx >= len(trace.user_turns):
                break
            nxt, done = trace.user_turns[user_idx], False
        else:
            nxt, done = simulate_user(trace.user_turns, messages)
        if done or not nxt:
            break
        messages.append({"role": "user", "content": nxt})

    final = responses[-1]["recommendations"]
    return {
        "trace": trace.name,
        "turns": sum(1 for m in messages if m["role"] == "user"),
        "recall@5": recall_at_k(final, trace.expected_urls),
        "n_final": len(final),
        "max_latency": max(latencies),
        "schema_errors": errors,
        "missed": [n for n, u in zip(trace.expected_names, trace.expected_urls)
                   if u not in [r["url"] for r in final[:5]]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="base URL of a running service (default: in-process)")
    ap.add_argument("--replay", action="store_true", help="send trace user turns verbatim")
    ap.add_argument("--max-messages", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="trace names, e.g. C1 C4")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", help="write per-trace results to this file")
    args = ap.parse_args()

    client = ChatClient(args.url)
    traces = [t for t in load_traces() if not args.only or t.name in args.only]
    results = []
    for t in traces:
        print(f"== {t.name}: expected {len(t.expected_urls)} items")
        try:
            r = run_trace(client, t, args.replay, args.max_messages, args.verbose)
        except Exception as e:  # a crash is a failed trace, not a crashed eval
            r = {"trace": t.name, "turns": 0, "recall@5": 0.0, "n_final": 0, "max_latency": 0,
                 "schema_errors": [f"crash: {e}"], "missed": t.expected_names}
        results.append(r)
        print(f"   recall@5={r['recall@5']:.2f} turns={r['turns']} recs={r['n_final']} "
              f"max_latency={r['max_latency']:.1f}s schema_errors={len(r['schema_errors'])}")
        if r["missed"]:
            print(f"   missed: {r['missed']}")
        for e in r["schema_errors"][:5]:
            print(f"   SCHEMA: {e}")

    mean = statistics.mean(r["recall@5"] for r in results) if results else 0.0
    print(f"\nMean Recall@5 over {len(results)} traces: {mean:.3f}")
    print(f"Schema-valid responses: {'yes' if not any(r['schema_errors'] for r in results) else 'NO'}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"mean_recall@5": mean, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
