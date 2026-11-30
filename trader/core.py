"""Shared config, paths and small state helpers."""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parent.parent
STATE = Path(os.getenv("TRADER_STATE", ROOT / "state"))
REPORTS = Path(os.getenv("TRADER_REPORTS", ROOT / "reports"))
ET = ZoneInfo("America/New_York")

STATE.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def now_et() -> datetime:
    return datetime.now(ET)


def session_of(ts: datetime) -> str:
    """pre / regular / post / closed (weekends + overnight). Holidays are caught by data staleness."""
    ts = ts.astimezone(ET)
    if ts.weekday() >= 5:
        return "closed"
    m = ts.hour * 60 + ts.minute
    if 4 * 60 <= m < 9 * 60 + 30:
        return "pre"
    if 9 * 60 + 30 <= m < 16 * 60:
        return "regular"
    if 16 * 60 <= m < 20 * 60:
        return "post"
    return "closed"


def read_json(name: str, default):
    p = STATE / name
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return default
    return default


def write_json(name: str, obj) -> None:
    (STATE / name).write_text(json.dumps(obj, indent=2, default=str))


def append_jsonl(name: str, obj) -> None:
    with open(STATE / name, "a") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def read_jsonl(name: str) -> list[dict]:
    p = STATE / name
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            pass
    return out


def has_alpaca() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


def has_claude() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY"))


def log_learning(kind: str, detail: str, evidence: dict | None = None) -> None:
    append_jsonl("learning_log.jsonl", {
        "ts": now_et().isoformat(timespec="seconds"),
        "type": kind, "detail": detail, "evidence": evidence or {},
    })


class BudgetExceeded(Exception):
    pass


def _cycle_start(reset_day: int) -> str:
    n = now_et()
    y, m = n.year, n.month
    if n.day < reset_day:
        m -= 1
        if m == 0:
            y, m = y - 1, 12
    return f"{y:04d}-{m:02d}-{reset_day:02d}"


def llm_budget() -> dict:
    """Spend this billing cycle and the resulting mode: full / saver / stopped."""
    L = load_config()["llm"]
    start = _cycle_start(L["cycle_reset_day"])
    led = read_json("llm_spend.json", {})
    if led.get("cycle_start") != start:
        hist = led.get("history", [])
        if led.get("cycle_start"):
            hist.append({"cycle_start": led["cycle_start"], "spent": led.get("spent", 0), "calls": led.get("calls", 0)})
        led = {"cycle_start": start, "spent": 0.0, "calls": 0, "by_model": {}, "history": hist[-12:]}
        write_json("llm_spend.json", led)
    frac = led["spent"] / L["monthly_budget_usd"]
    led["mode"] = "stopped" if frac >= L["stop_at"] else ("saver" if frac >= L["saver_mode_at"] else "full")
    led["budget"] = L["monthly_budget_usd"]
    return led


def claude_call(model: str, max_tokens: int, messages: list, system: str | None = None, purpose: str = ""):
    """One Claude call through the budget governor; extended thinking off to save tokens.
    Returns (text, usage). Raises BudgetExceeded when the cycle budget is used up."""
    import anthropic
    led = llm_budget()
    if led["mode"] == "stopped":
        raise BudgetExceeded(f"Claude budget used: ${led['spent']:.2f} of ${led['budget']}")
    client = anthropic.Anthropic()
    kw = dict(model=model, max_tokens=max_tokens, messages=messages)
    if system:
        kw["system"] = system
    try:
        msg = client.messages.create(thinking={"type": "disabled"}, **kw)
    except anthropic.BadRequestError:
        msg = client.messages.create(**kw)
    text = "".join(getattr(b, "text", "") for b in msg.content if getattr(b, "type", "") == "text")
    pin, pout = load_config()["llm"]["prices_per_mtok"].get(model, [5.0, 25.0])  # unknown model: assume pricey
    cost = (msg.usage.input_tokens * pin + msg.usage.output_tokens * pout) / 1e6
    led = read_json("llm_spend.json", led)
    led["spent"] = round(led.get("spent", 0) + cost, 6)
    led["calls"] = led.get("calls", 0) + 1
    bm = led.setdefault("by_model", {}).setdefault(model, {"calls": 0, "usd": 0.0, "in": 0, "out": 0})
    bm["calls"] += 1; bm["usd"] = round(bm["usd"] + cost, 6)
    bm["in"] += msg.usage.input_tokens; bm["out"] += msg.usage.output_tokens
    led.setdefault("by_purpose", {})[purpose or "other"] = round(led.get("by_purpose", {}).get(purpose or "other", 0) + cost, 6)
    for k in ("mode", "budget"):
        led.pop(k, None)
    write_json("llm_spend.json", led)
    return text, msg.usage
