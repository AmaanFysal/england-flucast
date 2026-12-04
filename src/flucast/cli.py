"""Command line interface: `uv run flucast <command>`."""

import argparse

from flucast import backtest, pipeline
from flucast.config import load_config
from flucast.fetch import take_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(prog="flucast", description="Weekly flu forecasts for England.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("snapshot", help="fetch UKHSA data and save it as a dated snapshot")
    sub.add_parser("check", help="run data checks on the newest snapshot")
    sub.add_parser("forecast", help="forecast from the newest snapshot").add_argument(
        "--force", action="store_true", help="forecast even if this data week already has a forecast"
    )
    sub.add_parser("score", help="score live forecasts and rewrite TRACK_RECORD.md")
    sub.add_parser("plot", help="chart the latest forecast")
    sub.add_parser("report", help="write reports/forecast_latest.md for the latest forecast")
    sub.add_parser("backtest", help="rolling-origin backtest over past seasons")
    sub.add_parser("weekly", help="snapshot, then forecast, chart, report and score")
    args = parser.parse_args()
    cfg = load_config()

    match args.command:
        case "snapshot":
            r = take_snapshot(cfg)
            print(f"{'New' if r.is_new else 'Unchanged, kept'} snapshot {r.snapshot_id}")
        case "check":
            release = pipeline.latest_release(cfg)
            newest = release.target["week"].max().date()
            print(f"Snapshot {release.snapshot_id} passed the release checks; newest week {newest}")
            for sid, reason in release.skipped.items():
                print(f"  not forecast this round: {sid} ({reason})")
        case "forecast":
            pipeline.run_forecast(cfg, force=args.force)
        case "score":
            print(pipeline.run_scoring(cfg))
        case "plot":
            print(pipeline.run_plot(cfg))
        case "report":
            print(pipeline.run_report(cfg))
        case "backtest":
            backtest.main(cfg)
        case "weekly":
            pipeline.run_weekly(cfg)
