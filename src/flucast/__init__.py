"""FluCast: weekly probabilistic forecasts of England's flu season."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flucast", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot", help="fetch UKHSA data and save it as a dated snapshot")
    sub.add_parser("check", help="run data checks on the newest snapshot")
    p = sub.add_parser("forecast", help="forecast from the newest snapshot")
    p.add_argument("--force", action="store_true", help="overwrite an existing forecast for this data week")
    sub.add_parser("score", help="score live forecasts and rewrite TRACK_RECORD.md")
    sub.add_parser("plot", help="draw the latest forecast to reports/forecast_latest.png")
    sub.add_parser("backtest", help="rolling-origin backtest over past seasons")
    sub.add_parser("weekly", help="snapshot, and if there is new data: forecast, plot and score")
    args = parser.parse_args(argv)

    if args.command == "snapshot":
        from flucast.fetch import take_snapshot

        r = take_snapshot()
        print(f"{'New' if r.is_new else 'Unchanged, kept'} snapshot {r.snapshot_id}")
    elif args.command == "check":
        from flucast.config import load_config
        from flucast.pipeline import checked_latest

        snapshot_id, target = checked_latest(load_config())
        print(f"Snapshot {snapshot_id} passed all checks; newest week {target['week'].max().date()}")
    elif args.command == "forecast":
        from flucast.pipeline import run_forecast

        run_forecast(force=args.force)
    elif args.command == "score":
        from flucast.pipeline import run_scoring

        print(run_scoring())
    elif args.command == "plot":
        from flucast.plot import plot_latest

        print(plot_latest())
    elif args.command == "backtest":
        from flucast.backtest import main as backtest_main

        backtest_main()
    elif args.command == "weekly":
        from flucast.pipeline import run_weekly

        run_weekly()
    return 0


if __name__ == "__main__":
    sys.exit(main())
