"""Shared helpers for the eval scripts: call the agent (in-process or over HTTP),
validate the response schema, and parse the sample traces."""
from __future__ import annotations

import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader for local runs (never used by the service itself)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_dotenv()

from app.catalog import Catalog  # noqa: E402

CATALOG = Catalog()
CATALOG_URLS = set(CATALOG.by_url)


class ChatClient:
    """Calls POST /chat over HTTP when url is given, else the agent in-process."""

    def __init__(self, url: str | None = None):
        self.url = url.rstrip("/") if url else None
        if not self.url:
            from app.agent import Agent

            self.agent = Agent(CATALOG)

    def chat(self, messages: list[dict]) -> tuple[dict, float]:
        t0 = time.monotonic()
        if self.url:
            import httpx

            r = httpx.post(f"{self.url}/chat", json={"messages": messages}, timeout=35)
            r.raise_for_status()
            body = r.json()
        else:
            body = self.agent.respond(messages)
        return body, time.monotonic() - t0


def schema_errors(resp: dict) -> list[str]:
    errs = []
    if not isinstance(resp, dict):
        return ["response is not an object"]
    if set(resp) != {"reply", "recommendations", "end_of_conversation"}:
        errs.append(f"keys are {sorted(resp)}")
    if not isinstance(resp.get("reply"), str):
        errs.append("reply not a string")
    if not isinstance(resp.get("end_of_conversation"), bool):
        errs.append("end_of_conversation not a bool")
    recs = resp.get("recommendations")
    if not isinstance(recs, list):
        errs.append("recommendations not a list")
        return errs
    if len(recs) > 10:
        errs.append(f"{len(recs)} recommendations (> 10)")
    for r in recs:
        if not isinstance(r, dict) or set(r) != {"name", "url", "test_type"}:
            errs.append(f"bad item {r}")
            continue
        if r["url"] not in CATALOG_URLS:
            errs.append(f"url not in catalog: {r['url']}")
        elif CATALOG.by_url[r["url"]].name != r["name"]:
            errs.append(f"name/url mismatch: {r['name']}")
    return errs


def recall_at_k(recs: list[dict], expected_urls: list[str], k: int = 5) -> float:
    if not expected_urls:
        return 0.0
    top = [r["url"] for r in recs[:k]]
    return sum(1 for u in expected_urls if u in top) / len(expected_urls)


@dataclass
class Trace:
    name: str
    user_turns: list[str]
    expected_urls: list[str]
    expected_names: list[str] = field(default_factory=list)


def parse_trace(path: Path) -> Trace:
    """Parse sample_cases/Cx.md: user messages (blockquotes) and the final shortlist
    (the URLs in the last agent table)."""
    text = path.read_text(encoding="utf-8")
    users = []
    for block in re.split(r"\*\*User\*\*", text)[1:]:
        body = block.split("**Agent**")[0]
        lines = [ln[1:].strip() if ln.startswith(">") else None for ln in body.strip().splitlines()]
        msg = "\n".join(ln for ln in lines if ln is not None).strip()
        if msg:
            users.append(msg)
    agent_blocks = re.split(r"\*\*Agent\*\*", text)[1:]
    expected, names = [], []
    for block in reversed(agent_blocks):
        rows = re.findall(r"^\|\s*\d+\s*\|\s*([^|]+?)\s*\|.*<(https://www\.shl\.com[^>]+)>", block, re.M)
        if rows:
            names = [n for n, _ in rows]
            expected = [u for _, u in rows]
            break
    return Trace(path.stem, users, expected, names)


def load_traces(folder: Path = ROOT / "sample_cases") -> list[Trace]:
    files = sorted(folder.glob("*.md"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    return [parse_trace(p) for p in files]
