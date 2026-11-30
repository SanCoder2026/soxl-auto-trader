"""Market-moving event calendar for SOXL.
Each event is mapped to the trading day whose OPEN carries the surprise ("gap day"):
  * chip earnings after the close on D -> gap day = next trading day; before the open on D -> gap day = D
  * US jobs report (8:30 am, usually the first Friday) -> gap day = release day
  * FOMC decision (2:00 pm) -> 'fomc day' (moves happen intraday; kept separate)
Sources: Yahoo earnings dates (yfinance), first-Friday rule for jobs, federalreserve.gov FOMC calendars."""
from __future__ import annotations

import re

import pandas as pd

CHIPS = ["NVDA", "AVGO", "AMD", "MU", "TSM", "ASML", "QCOM", "INTC", "TXN", "AMAT", "LRCX", "KLAC"]
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def _next_bday(d, days):
    later = days[days > d]
    return later[0] if len(later) else None


def chip_earnings(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    import yfinance as yf
    rows = []
    for t in CHIPS:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=100)
        except Exception as e:
            print(f"[events] {t}: {e}")
            continue
        if ed is None or not len(ed):
            continue
        for ts in ed.index:
            ts = pd.Timestamp(ts).tz_convert("America/New_York") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts)
            d = pd.Timestamp(ts.date())
            mins = ts.hour * 60 + ts.minute
            if mins >= 16 * 60 or (mins == 0 and t not in ("TSM", "ASML")):  # after close (00:00 = unknown -> assume after close, US names)
                gd = _next_bday(d, trading_days)
            elif mins < 9 * 60 + 30 or t in ("TSM", "ASML"):  # pre-market (foreign names report before the US open)
                gd = d if d in trading_days else _next_bday(d, trading_days)
            else:
                gd = d
            if gd is not None:
                rows.append({"gap_day": gd, "type": "earnings", "name": t})
    df = pd.DataFrame(rows)
    print(f"[events] chip earnings: {len(df)} events" + (f" from {df.gap_day.min().date()}" if len(df) else ""))
    return df


def jobs_reports(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """US employment report: first Friday of the month (approximation; a few months shift by a week)."""
    rows = []
    for m in pd.date_range(trading_days[0], trading_days[-1], freq="MS"):
        fri = m + pd.offsets.Week(weekday=4) if m.weekday() != 4 else m
        if fri in trading_days:
            rows.append({"gap_day": fri, "type": "jobs", "name": "NFP"})
    print(f"[events] jobs reports: {len(rows)}")
    return pd.DataFrame(rows)


def fomc_days(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    import requests
    dates = set()
    hdr = {"User-Agent": "Mozilla/5.0 research"}
    pages = ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"] + \
            [f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" for y in range(2008, 2021)]
    for url in pages:
        try:
            html = requests.get(url, headers=hdr, timeout=20).text
        except Exception as e:
            print(f"[events] FOMC page failed {url}: {e}")
            continue
        if "historical" in url:
            y = int(re.search(r"(\d{4})", url.split("historical")[1]).group(1))
            for mo, d1, d2 in re.findall(rf"({MONTHS})\s+(\d{{1,2}})(?:-(\d{{1,2}}))?\s+(?:FOMC\s+)?Meeting", html):
                try:
                    dates.add(pd.Timestamp(f"{mo} {d2 or d1} {y}"))
                except Exception:
                    pass
        else:  # current calendars page: year panels then "<month> ... <days>"
            parts = re.split(r"(\d{4}) FOMC Meetings", html)
            for i in range(1, len(parts) - 1, 2):
                y = int(parts[i]); body = parts[i + 1]
                for mo, d1, d2 in re.findall(rf"fomc-meeting__month[^>]*>\s*<strong>({MONTHS})(?:/[A-Za-z]+)?</strong>.*?fomc-meeting__date[^>]*>(\d{{1,2}})(?:-(\d{{1,2}}))?",
                                             body, re.S):
                    try:
                        dates.add(pd.Timestamp(f"{mo} {d2 or d1} {y}"))
                    except Exception:
                        pass
    rows = [{"gap_day": d, "type": "fomc", "name": "FOMC"} for d in sorted(dates) if d in trading_days]
    print(f"[events] FOMC decision days: {len(rows)}" + (f" from {rows[0]['gap_day'].date()}" if rows else ""))
    return pd.DataFrame(rows)


def load_events(trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    parts = [chip_earnings(trading_days), jobs_reports(trading_days), fomc_days(trading_days)]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    return df.drop_duplicates(["gap_day", "type", "name"])
