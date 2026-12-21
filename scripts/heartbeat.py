"""Heartbeat scheduler: GitHub cron is unreliable (runs hours late or never), so this job stays awake and
dispatches the bot's workflows at the right New York times, then re-dispatches itself before the 6-hour job limit.
workflow_dispatch from GITHUB_TOKEN is allowed to start runs, so the chain keeps itself alive; sparse crons on the
heartbeat workflow restart it if it ever dies. Read-only apart from dispatching."""
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
REPO = os.environ["GITHUB_REPOSITORY"]
TOKEN = os.environ["GH_TOKEN"]
RUN_ID = os.environ.get("GITHUB_RUN_ID", "")
LIFE = 5 * 3600 + 40 * 60  # leave margin under the 6h job cap
API = f"https://api.github.com/repos/{REPO}"


def api(method, path, body=None):
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        txt = r.read()
        return json.loads(txt) if txt else {}


def dispatch(wf, inputs=None):
    for i in range(3):
        try:
            api("POST", f"/actions/workflows/{wf}/dispatches", {"ref": "main", "inputs": inputs or {}})
            print(f"{datetime.now(ET):%a %H:%M:%S} dispatched {wf} {inputs or ''}", flush=True)
            return
        except Exception as e:
            print("dispatch failed", wf, e, flush=True); time.sleep(10 * (i + 1))


def other_heartbeat_running():
    runs = api("GET", "/actions/workflows/soxl-heartbeat.yml/runs?status=in_progress&per_page=10").get("workflow_runs", [])
    return [r["id"] for r in runs if str(r["id"]) != RUN_ID]


def newer_heartbeat_running():
    """Newest heartbeat wins: an older one that sees a newer one steps aside (a stalled run can't block restarts)."""
    try:
        return [i for i in other_heartbeat_running() if RUN_ID and int(i) > int(RUN_ID)]
    except Exception:
        return []


def due(t: datetime):
    """Workflows due at minute t (ET). Weekday 0=Mon."""
    wd, hm = t.weekday(), t.hour * 60 + t.minute
    out = []
    if wd < 5:
        if 9 * 60 + 30 <= hm <= 16 * 60 and t.minute % 15 == 0 or hm in (15 * 60 + 40, 15 * 60 + 50):
            out.append(("soxl-trade.yml", None))          # every 15 min in market hours + 2 extra near the close
        if (4 * 60 <= hm < 9 * 60 + 30 or 16 * 60 <= hm < 20 * 60) and t.minute % 30 == 10:
            out.append(("soxl-overnight.yml", None))      # after-hours / pre-market watch
        if hm in (9 * 60 + 5, 16 * 60 + 35):
            out.append(("soxl-news.yml", None))
        if hm == 21 * 60 + 15:
            out.append(("soxl-learn.yml", None))          # nightly postmortem + tournament + signals + protect
        if hm == 9 * 60 + 36:
            out.append(("soxl-cc.yml", {"board": "1"}))  # daily covered-call board + manage(state/cc_positions.txt)
        if wd in (0, 1) and hm == 9 * 60 + 45:
            out.append(("soxl-cc.yml", None))             # weekly covered-call pick (Tue only if Mon was missed: workflow skips)
    # Overnight session (24/5 venues: Sun 8pm -> Fri 8pm ET): hourly price watch at :40 so the Sunday-evening and
    # late-night updates have fresh prices (watch only; the bot does not trade extended hours). Santosh, Dec 20 2026.
    night = (wd in (6, 0, 1, 2, 3) and hm >= 20 * 60) or (wd in (0, 1, 2, 3, 4) and hm < 4 * 60)
    if night and t.minute == 40:
        out.append(("soxl-overnight.yml", None))
    if wd == 5 and hm == 9 * 60:
        out.append(("soxl-weekly.yml", None))
    return out


def main():
    others = other_heartbeat_running()
    if others:
        print("older heartbeat(s) still listed as running:", others, "- taking over (newest wins)")
    start = time.time()
    t = datetime.now(ET).replace(second=0, microsecond=0)
    while time.time() - start < LIFE:
        t += timedelta(minutes=1)
        wait = (t - datetime.now(ET)).total_seconds()
        if wait > 0:
            time.sleep(wait)
        todo = due(t)
        if todo and newer_heartbeat_running():
            print("a newer heartbeat is running - exiting"); return
        for wf, inp in todo:
            if wf == "soxl-cc.yml" and not inp and t.weekday() == 1:
                continue  # Tuesday cc only via its own cron backup (Mon holiday)
            dispatch(wf, inp)
    if not newer_heartbeat_running():
        dispatch("soxl-heartbeat.yml")


if __name__ == "__main__":
    main()
