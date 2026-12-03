"""Fan chart of the latest LightGBM forecast for every series (small multiples)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from flucast.config import load_config, repo_path  # noqa: E402
from flucast.features import complete_weeks, series_categories  # noqa: E402

BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"


def plot_latest(cfg: dict | None = None, model: str = "lightgbm", weeks_shown: int = 20) -> str:
    from flucast.pipeline import checked_latest, load_forecasts

    cfg = cfg or load_config()
    _, target = checked_latest(cfg)
    fc = load_forecasts(cfg)
    fc = fc[(fc["model"] == model) & (fc["origin_week"] == fc["origin_week"].max())]
    if fc.empty:
        raise ValueError("No forecasts to plot.")
    origin = fc["origin_week"].iloc[0]
    forecast_date = fc["forecast_date"].iloc[0]

    series = series_categories(cfg)
    fig, axes = plt.subplots(6, 3, figsize=(12, 17), sharex=True)
    start = origin - pd.Timedelta(weeks=weeks_shown)
    for ax, sid in zip(axes.flat, series, strict=True):
        # Full weekly grid so missing weeks break the line instead of being bridged.
        obs = complete_weeks(target[target["series_id"] == sid])
        obs = obs[obs["week"] >= start]
        f = fc[fc["series_id"] == sid].pivot(index="target_week", columns="quantile", values="value")
        if not f.empty:
            # Join the fan to the last observed point so the band starts at the data.
            last = obs[obs["week"] == origin]["value"]
            if not last.empty:
                f.loc[origin] = last.iloc[0]
                f = f.sort_index()
            ax.fill_between(f.index, f[0.05], f[0.95], color=BLUE, alpha=0.15, linewidth=0)
            ax.fill_between(f.index, f[0.25], f[0.75], color=BLUE, alpha=0.30, linewidth=0)
            ax.plot(f.index, f[0.5], color=BLUE, linewidth=2)
        ax.plot(obs["week"], obs["value"], color=INK, linewidth=2, marker="o", markersize=3)
        geo, age = sid.split("|")
        ax.set_title(f"{geo}, {'all ages' if age == 'all' else 'age ' + age}", fontsize=10, color=INK, loc="left")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=4))

    handles = [
        plt.Line2D([], [], color=INK, linewidth=2, marker="o", markersize=3, label="Observed"),
        plt.Line2D([], [], color=BLUE, linewidth=2, label="Forecast median"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.30, linewidth=0, label="50% interval"),
        plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.15, linewidth=0, label="90% interval"),
    ]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, bbox_to_anchor=(0.01, 0.975), fontsize=9)
    fig.suptitle(
        f"Influenza hospital admissions per 100,000, England: FluCast {model} forecast made {forecast_date}"
        f" (data to week starting {origin.date()})",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = repo_path("reports/forecast_latest.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)
    return str(out)
