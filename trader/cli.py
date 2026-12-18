"""python -m trader.cli {cycle|learn|review|news|overnight}"""
import json
import sys


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cycle"
    force = "--force" in sys.argv
    if cmd == "cycle":  # v2: daily tournament executor
        from .executor import run_daily_cycle
        ph = next((a.split("=")[1] for a in sys.argv if a.startswith("--phase=")), None)
        run_daily_cycle(force_phase=ph)
    elif cmd == "learn":  # v2: nightly strategy tournament
        from .tournament import run_tournament
        b = run_tournament(force_reselect="--reselect" in sys.argv)
        print(json.dumps({k: b[k] for k in ("chosen", "selected_on", "target", "data_through", "n_configs")}, indent=1))
        print(json.dumps(b["leaderboard"][:8], indent=1))
    elif cmd == "protect":  # nightly: resting Alpaca stop for the next session
        from .executor import arm_next_session
        print(arm_next_session())
    elif cmd == "cycle-hourly":  # v1 (retired: no edge in 10-year test)
        from .engine import run_cycle
        run_cycle(force=force)
    elif cmd == "learn-hourly":
        from .learner import run_learning
        r = run_learning()
        print(json.dumps({"full": r["full"], "oos": r["oos"], "params": r["brain"]["params"],
                          "weights": r["brain"]["weights"], "blocks": r["brain"]["blocks"]}, indent=1, default=str))
    elif cmd == "review":
        from .review import run_review
        print(run_review())
    elif cmd == "postmortem":
        from .review import run_postmortem
        print(run_postmortem())
    elif cmd == "budget":
        from .core import llm_budget
        print(json.dumps(llm_budget(), indent=1))
    elif cmd == "alpaca-check":
        import os, time
        from alpaca.trading.client import TradingClient
        from alpaca.trading.requests import LimitOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce
        from .data import latest_price
        c = TradingClient(os.environ["ALPACA_API_KEY"], os.environ["ALPACA_SECRET_KEY"], paper=True)
        a = c.get_account()
        print(f"[alpaca] paper account {a.account_number} status={a.status} equity=${float(a.equity):,.2f} "
              f"buying_power=${float(a.buying_power):,.2f}")
        for s in ("SOXL", "SOXS"):
            px, ts = latest_price(s)
            print(f"[alpaca] {s} last trade ${px:.2f} at {ts}")
            asset = c.get_asset(s)
            print(f"[alpaca] {s} tradable={asset.tradable} fractionable={asset.fractionable}")
        o = c.submit_order(LimitOrderRequest(symbol="SOXL", qty=1, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                                             limit_price=1.00))  # far below market: cannot fill
        print(f"[alpaca] test order accepted: {o.status}")
        time.sleep(2)
        c.cancel_order_by_id(o.id)
        print(f"[alpaca] test order cancelled: {c.get_order_by_id(o.id).status}")
        print("[alpaca] CONNECTION OK")
    elif cmd == "overnight":  # watch after-hours / pre-market prices (no orders)
        from .overnight import record
        record(force=force)
    elif cmd == "cc":  # weekly covered-call suggestion (advice only, no orders)
        from .covered_call import run
        run()
    elif cmd == "cc-roll":  # e.g. cc-roll 60:5,62:5 -5
        from .covered_call import roll_check
        roll_check(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else -5.0,
                   out=len(sys.argv) > 4 and sys.argv[4] == "out")
    elif cmd == "flow":  # nightly unusual-call-buying / MACD-cross watch (no orders)
        from .flow_watch import run as flow
        flow()
    elif cmd == "signals":  # nightly indicator-vs-price tracker (no orders)
        from .signal_tracker import run as track
        track()
    elif cmd == "cc-board":  # daily price board; no strikes needed (also runs manage on state/cc_positions.txt)
        from .covered_call import board
        board()
    elif cmd == "cc-manage":  # e.g. cc-manage 60:5,62:5
        from .covered_call import manage
        manage(sys.argv[2])
    elif cmd == "news":
        from .core import load_config
        from .news import maybe_update_news
        print(maybe_update_news(load_config(), force=True))
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
