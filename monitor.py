"""Live paper-trading monitor — the 'test it for a few hours' mode.

Run:  python monitor.py --hours 4
Every cycle it refreshes data + news, resolves matured predictions in the
journal (self-learning), fine-tunes if any predictions failed, makes new
predictions, and appends to reports/live_test_report.md.
"""
import argparse
import time

from config import ASSETS
import journal
from pipeline import run_asset
from config import REPORT_PATH


def cycle(i, fine_tune):
    print(f"\n########## cycle {i} — {time.strftime('%H:%M:%S')} ##########")
    for name, asset in ASSETS.items():
        try:
            run_asset(name, asset, do_train=fine_tune)
        except Exception as e:
            print(f"[error] {name}: {e}")
    st = journal.stats()
    line = (f"| {time.strftime('%Y-%m-%d %H:%M')} | {st.get('total',0)} "
            f"| {st.get('resolved',0)} | {st.get('accuracy','–')} |")
    rep = REPORT_PATH / "live_test_report.md"
    if not rep.exists():
        rep.write_text("# Live Paper-Trading Test\n\n"
                       "| time (UTC) | predictions | resolved | rolling accuracy |\n"
                       "|---|---|---|---|\n")
    rep.write_text(rep.read_text() + line + "\n")
    print("journal:", st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=4.0)
    ap.add_argument("--interval-min", type=float, default=15.0,
                    help="minutes between cycles (match intraday bar size)")
    args = ap.parse_args()

    end = time.time() + args.hours * 3600
    i = 0
    while time.time() < end:
        i += 1
        cycle(i, fine_tune=(i % 4 == 1))   # fine-tune every 4th cycle
        sleep = args.interval_min * 60
        if time.time() + sleep > end:
            break
        print(f"sleeping {args.interval_min:.0f} min …")
        time.sleep(sleep)
    print("\nDone. See reports/live_test_report.md and the journal for results.")


if __name__ == "__main__":
    main()
