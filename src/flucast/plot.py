"""Fan chart of one forecast round for every series (small multiples)."""

from pathlib import Path

import matplotlib.dates as mdates
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
WEEKS_SHOWN = 20


def plot_round(target: pd.DataFrame, forecast: pd.DataFrame, series: list[str], out: Path) -> None:
    """`target` must contain every week (missing weeks as NaN) so gaps break the line."""
    origin = forecast["origin_week"].iloc[0]
    start = origin - pd.Timedelta(weeks=WEEKS_SHOWN)
    fig = Figure(figsize=(12, 17))
    axes = fig.subplots(6, 3, sharex=True)

    for ax, sid in zip(axes.flat, series, strict=True):
        obs = target[(target["series_id"] == sid) & (target["week"] >= start)]
        f = forecast[forecast["series_id"] == sid].pivot(index="target_week", columns="quantile", values="value")
        if not f.empty:
            # Start the fan at the last observed value so it joins the data.
            f.loc[origin] = obs.loc[obs["week"] == origin, "value"].iloc[0]
            f = f.sort_index()
            ax.fill_between(f.index, f[0.05], f[0.95], color=BLUE, alpha=0.15, linewidth=0)
            ax.fill_between(f.index, f[0.25], f[0.75], color=BLUE, alpha=0.30, linewidth=0)
            ax.plot(f.index, f[0.5], color=BLUE, linewidth=2)
        ax.plot(obs["week"], obs["value"], color=INK, linewidth=2, marker="o", markersize=3)

        geo, age = sid.split("|")
        title = f"{geo}, {'all ages' if age == 'all' else 'age ' + age}"
        ax.set_title(title + ("" if not f.empty else " (not forecast this week)"), fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=4))

    handles = [
        Line2D([], [], color=INK, linewidth=2, marker="o", markersize=3, label="Observed"),
        Line2D([], [], color=BLUE, linewidth=2, label="Forecast median"),
        Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.30, linewidth=0, label="50% interval"),
        Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.15, linewidth=0, label="90% interval"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.975), fontsize=9)
    model, forecast_date = forecast["model"].iloc[0], forecast["forecast_date"].iloc[0]
    fig.suptitle(
        f"Influenza hospital admissions per 100,000, England: FluCast {model} forecast made {forecast_date}"
        f" (data to week starting {origin.date()})",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
