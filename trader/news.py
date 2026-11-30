"""News & policy sentiment with Claude Haiku — token-lean by design:
only new, de-duplicated headlines are sent, titles only, at most every few hours,
with a tiny JSON answer. Typical call: ~1-2k input tokens, <200 output tokens."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone

from .core import STATE, has_alpaca, has_claude, now_et, read_json, write_json

WATCH = ["SOXL", "SOXX", "SMH", "NVDA", "AMD", "TSM", "AVGO", "ASML", "MU", "INTC", "QQQ"]

SYSTEM = ("You score market news for a trader who switches between SOXL (3x long semiconductors) and "
          "SOXS (3x short). Consider chip demand, AI capex, export controls/tariffs, Fed/rates, macro data, "
          "earnings. Reply with JSON only: {\"score\": -1..1 (bullish>0 for semis over the next 1-3 days), "
          "\"confidence\": 0..1, \"event_risk\": 0..1 (chance of a big scheduled/unscheduled shock in 24h), "
          "\"drivers\": [max 3 short strings]}")


def _headlines() -> list[dict]:
    items = []
    if has_alpaca():
        try:
            from alpaca.data.historical.news import NewsClient
            from alpaca.data.requests import NewsRequest
            c = NewsClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"])
            res = c.get_news(NewsRequest(symbols=",".join(WATCH), start=datetime.now(timezone.utc) - timedelta(hours=24),
                                         limit=50))
            for n in res.data.get("news", []):
                items.append({"title": n.headline, "ts": str(n.created_at)})
        except Exception as e:
            print(f"[news] alpaca news failed: {e}")
    if not items:
        import yfinance as yf
        for s in WATCH[:6]:
            try:
                for n in (yf.Ticker(s).news or [])[:10]:
                    c = n.get("content", n)
                    t = c.get("title")
                    if t:
                        items.append({"title": t, "ts": c.get("pubDate", "")})
            except Exception as e:
                print(f"[news] yfinance {s}: {e}")
    return items


def current_event_risk(max_age_hours: float = 8) -> float:
    p = STATE / "news.csv"
    if not p.exists():
        return 0.0
    import pandas as pd
    df = pd.read_csv(p)
    if not len(df):
        return 0.0
    last = df.iloc[-1]
    age = now_et() - datetime.fromisoformat(str(last["ts"]))
    return float(last.get("event_risk", 0)) if age < timedelta(hours=max_age_hours) else 0.0


def maybe_update_news(cfg: dict, force: bool = False) -> dict | None:
    L = cfg["llm"]
    if not (L["enabled"] and has_claude()):
        return None
    from .core import llm_budget
    mode = llm_budget()["mode"]
    if mode == "stopped":
        print("[news] Claude budget reached for this cycle — skipping")
        return None
    every = L["news_every_hours_full"] if mode == "full" else L["news_every_hours_saver"]
    meta = read_json("news_meta.json", {"last": None, "seen": []})
    now = now_et()
    if meta["last"] and not force and now - datetime.fromisoformat(meta["last"]) < timedelta(hours=every) - timedelta(minutes=5):
        return None
    meta["last"] = now.isoformat()
    seen = set(meta["seen"])
    fresh = []
    for it in _headlines():
        h = hashlib.md5(it["title"].lower().encode()).hexdigest()[:12]
        if h not in seen:
            seen.add(h)
            fresh.append(it["title"][:160])
    meta["seen"] = list(seen)[-600:]
    write_json("news_meta.json", meta)
    if not fresh:
        print("[news] no new headlines — no Claude call")
        return None
    fresh = fresh[: L["max_headlines"]]
    from .core import claude_call
    text, usage = claude_call(L["daily_model"], 400, [{"role": "user", "content": f"Time {now:%Y-%m-%d %H:%M} ET. New headlines:\n" +
                              "\n".join(f"- {t}" for t in fresh)}], system=SYSTEM, purpose="news")
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0)) if m else {}
    from .core import session_of
    row = {"ts": now.isoformat(timespec="seconds"), "session": session_of(now), "score": float(data.get("score", 0)),
           "confidence": float(data.get("confidence", 0)), "event_risk": float(data.get("event_risk", 0)),
           "n_headlines": len(fresh), "drivers": " | ".join(data.get("drivers", []))[:300],
           "in_tokens": usage.input_tokens, "out_tokens": usage.output_tokens, "model": L["daily_model"]}
    p = STATE / "news.csv"
    import csv
    if p.exists():  # migrate older files that lack newer columns
        import pandas as pd
        old = pd.read_csv(p)
        if list(old.columns) != list(row):
            for c in row:
                if c not in old.columns:
                    old[c] = ""
            old[list(row)].to_csv(p, index=False)
    new = not p.exists()
    with open(p, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"[news] score {row['score']:+.2f} conf {row['confidence']:.2f} ({len(fresh)} headlines, "
          f"{row['in_tokens']}+{row['out_tokens']} tokens)")
    return row
