"""Figures for the FluCast paper, built from the repository's data.

Run from the repository root:  uv run python docs/paper/make_figures.py
Writes PNGs to docs/images/.
"""

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from flucast.config import load_config, repo_path
from flucast.data import season_of, season_start, season_week
from flucast.features import complete_weeks, series_categories
from flucast.models import LightGBMModel
from flucast.pipeline import checked_latest, load_forecasts
from flucast.score import summarise

OUT = repo_path("docs/images")
BLUE, INK, GREY, LIGHT, GRID = "#257de0", "#191919", "#9a9a9a", "#d4d4d4", "#e7e7e7"
COL, WIDE = 3.3, 6.9  # inches: one column and full page width
FONT = {"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial"], "font.size": 7.5}


def new_fig(w: float, h: float) -> Figure:
    import matplotlib as mpl

    mpl.rcParams.update(FONT)
    return Figure(figsize=(w, h))


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors="#444444", length=2)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig: Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=300, facecolor="white")
    print("wrote", name)


def seasons_figure(target: pd.DataFrame) -> None:
    """England, all ages: each season aligned by week of season."""
    e = target[target["series_id"] == "England|all"].copy()
    e["season"] = season_of(e["week"])
    e["sw"] = season_week(e["week"])
    fig = new_fig(COL, 2.35)
    ax = fig.subplots()
    for s, g in e[e["season"].between(2015, 2026) & ~e["season"].isin([2020, 2021])].groupby("season"):
        current = s == 2026
        ax.plot(
            g["sw"],
            g["value"],
            color=BLUE if current else LIGHT,
            lw=1.6 if current else 0.9,
            zorder=3 if current else 2,
        )
        top = g.loc[g["value"].idxmax()]
        if not current and top["value"] > 6:
            dx = -26 if s == 2017 else 2  # keep the 2017/18 and 2023/24 labels apart
            ax.annotate(
                f"{s}/{(s + 1) % 100:02d}",
                (top["sw"], top["value"]),
                xytext=(dx, 2),
                textcoords="offset points",
                fontsize=6.3,
                color="#555555",
            )
    last = e[e["season"] == 2026].iloc[-1]
    ax.annotate(
        "2026/27",
        (last["sw"], last["value"]),
        xytext=(-30, 4),
        textcoords="offset points",
        fontsize=6.8,
        color=BLUE,
        fontweight="bold",
    )
    months = pd.date_range("2025-07-01", "2026-06-01", freq="MS")
    ticks = [(m - season_start(2025)).days / 7 for m in months]
    ax.set_xticks(ticks[2:11], [m.strftime("%b") for m in months][2:11])
    ax.set_xlim(8, 42)
    ax.set_ylim(0, 19)
    ax.set_ylabel("admissions per 100,000")
    style(ax)
    save(fig, "fig_seasons.png")


def coverage_figure(target: pd.DataFrame) -> None:
    """Share of weeks with data, by series and season."""
    g = complete_weeks(target)
    g["season"] = season_of(g["week"])
    tab = g.assign(p=g["value"].notna()).pivot_table(index="series_id", columns="season", values="p", aggfunc="mean")
    tab = tab.reindex(series_categories(load_config()))[[c for c in tab.columns if c >= 2020]]
    fig = new_fig(COL, 3.0)
    ax = fig.subplots()
    im = ax.imshow(tab.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(tab.columns)), [f"{c % 100:02d}/{(c + 1) % 100:02d}" for c in tab.columns], fontsize=6)
    labels = [s.replace("|all", "").replace("England|", "England ") for s in tab.index]
    labels = [lab if lab != "England" else "England all ages" for lab in labels]
    ax.set_yticks(range(len(tab.index)), labels, fontsize=6.5)
    for (i, j), v in np.ndenumerate(tab.to_numpy(dtype=float)):
        if not np.isnan(v) and v < 0.995:
            ax.text(
                j,
                i,
                f"{v:.0%}".replace("%", ""),
                ha="center",
                va="center",
                fontsize=5.6,
                color="white" if v > 0.6 else INK,
            )
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("share of weeks with data", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    save(fig, "fig_coverage.png")


def backtest_figure(scores: pd.DataFrame) -> None:
    """Relative WIS and interval coverage by horizon."""
    s = summarise(scores, ["model", "horizon"])
    fig = new_fig(WIDE, 2.15)
    a1, a2 = fig.subplots(1, 2)
    styles = {"naive": (GREY, "s", "--"), "seasonal": ("#7f7f7f", "^", ":"), "lightgbm": (BLUE, "o", "-")}
    names = {"naive": "Naive", "seasonal": "Seasonal", "lightgbm": "LightGBM"}
    for m, (c, mk, ls) in styles.items():
        d = s[s["model"] == m]
        a1.plot(d["horizon"], d["rel_wis"], color=c, marker=mk, ls=ls, lw=1.3, ms=3.5, label=names[m])
    a1.set_ylim(0, 2.1)
    a1.set_ylabel("WIS relative to naive")
    a1.set_title("(a) Relative WIS, all 18 series", loc="left", fontsize=7.5)
    a1.legend(frameon=False, fontsize=6.5)
    for m, (c, mk, _) in styles.items():
        if m == "seasonal":
            continue
        d = s[s["model"] == m]
        a2.plot(d["horizon"], d["cover_90"], color=c, marker=mk, lw=1.3, ms=3.5, label=f"{names[m]}, 90%")
        a2.plot(
            d["horizon"],
            d["cover_50"],
            color=c,
            marker=mk,
            lw=1.3,
            ms=3.5,
            ls=":",
            mfc="white",
            label=f"{names[m]}, 50%",
        )
    for nominal in (0.5, 0.9):
        a2.axhline(nominal, color=INK, lw=0.6, ls=(0, (1, 2)))
    a2.set_ylim(0.3, 1.0)
    a2.set_ylabel("empirical coverage")
    a2.set_title("(b) Interval coverage (dotted lines: nominal)", loc="left", fontsize=7.5)
    a2.legend(frameon=False, fontsize=6.3, ncol=2, loc="center", bbox_to_anchor=(0.5, 0.6))
    for ax in (a1, a2):
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("horizon (weeks after newest data)")
        style(ax)
    save(fig, "fig_backtest.png")


def backtest_example_figure(target: pd.DataFrame) -> None:
    """2025/26, England all ages: 1- and 3-week-ahead LightGBM forecasts against what happened."""
    bt = pd.read_csv(repo_path("data/backtest/forecasts.csv.gz"), parse_dates=["target_week", "forecast_date"])
    e = bt[(bt["series_id"] == "England|all") & (bt["model"] == "lightgbm")]
    e = e[e["target_week"].between("2025-10-01", "2026-04-30")]
    obs = target[(target["series_id"] == "England|all") & target["week"].between("2025-09-15", "2026-04-30")]
    fig = new_fig(WIDE, 2.0)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, h in zip(axes, [1, 3], strict=True):
        f = e[e["horizon"] == h].pivot(index="target_week", columns="quantile", values="value")
        ax.fill_between(f.index, f[0.05], f[0.95], color=BLUE, alpha=0.15, lw=0)
        ax.fill_between(f.index, f[0.25], f[0.75], color=BLUE, alpha=0.32, lw=0)
        ax.plot(f.index, f[0.5], color=BLUE, lw=1.3)
        ax.plot(obs["week"], obs["value"], color=INK, lw=1, marker="o", ms=2)
        ax.set_title(f"({'a' if h == 1 else 'b'}) {h}-week-ahead forecasts, 2025/26", loc="left", fontsize=7.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        style(ax)
    axes[0].set_ylabel("admissions per 100,000")
    handles = [
        Line2D([], [], color=INK, marker="o", ms=2, lw=1, label="observed"),
        Line2D([], [], color=BLUE, lw=1.3, label="median"),
        Patch(color=BLUE, alpha=0.32, lw=0, label="50% interval"),
        Patch(color=BLUE, alpha=0.15, lw=0, label="90% interval"),
    ]
    axes[1].legend(handles=handles, frameon=False, fontsize=6.3, loc="upper right")
    save(fig, "fig_backtest_example.png")


def importance_figure(target: pd.DataFrame, cfg: dict) -> None:
    """Share of total gain per feature in the median model fitted for round 0."""
    m = LightGBMModel(cfg)
    m.fit(target, target["week"].max())
    b = m.models[0.5]
    imp = pd.Series(b.feature_importance("gain"), index=b.feature_name())
    imp = (imp / imp.sum()).sort_values()
    labels = {
        "ly0": "level (log rate)",
        "d1": "change, last week",
        "d2": "change, 1 week earlier",
        "d3": "change, 2 weeks earlier",
        "d4w": "change over 4 weeks",
        "below_max8": "distance below 8-week high",
        "horizon": "horizon",
        "sw": "season week",
        "sw_sin": "season week (sine)",
        "sw_cos": "season week (cosine)",
        "series": "series",
    }
    timing = {"sw", "sw_sin", "sw_cos"}
    fig = new_fig(COL, 2.3)
    ax = fig.subplots()
    ax.barh(
        [labels[i] for i in imp.index],
        imp.values,
        color=[BLUE if i in timing else GREY for i in imp.index],
        height=0.65,
    )
    for y, v in enumerate(imp.values):
        ax.text(v + 0.004, y, f"{v:.0%}", va="center", fontsize=6.3, color="#444444")
    ax.set_xlim(0, imp.max() * 1.2)
    ax.set_xlabel("share of total gain")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    style(ax)
    ax.grid(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_importance.png")


def live_figure(target: pd.DataFrame, cfg: dict) -> None:
    """Round 0: LightGBM forecast for six of the 18 series."""
    fc = load_forecasts(cfg)
    fc = fc[(fc["model"] == "lightgbm") & (fc["origin_week"] == fc["origin_week"].min())]
    origin = fc["origin_week"].iloc[0]
    grid = complete_weeks(target)
    picks = ["England|all", "England|05-14", "England|85+", "London|all", "North West|all", "North East|all"]
    fig = new_fig(WIDE, 3.6)
    axes = fig.subplots(2, 3, sharex=True)
    for ax, sid in zip(axes.flat, picks, strict=True):
        obs = grid[(grid["series_id"] == sid) & (grid["week"] > origin - pd.Timedelta(weeks=14))]
        f = fc[fc["series_id"] == sid].pivot(index="target_week", columns="quantile", values="value")
        f.loc[origin] = obs.loc[obs["week"] == origin, "value"].iloc[0]
        f = f.sort_index()
        ax.fill_between(f.index, f[0.05], f[0.95], color=BLUE, alpha=0.15, lw=0)
        ax.fill_between(f.index, f[0.25], f[0.75], color=BLUE, alpha=0.32, lw=0)
        ax.plot(f.index, f[0.5], color=BLUE, lw=1.4)
        ax.plot(obs["week"], obs["value"], color=INK, lw=1.2, marker="o", ms=2.2)
        ax.axvline(origin, color=GREY, lw=0.6, ls=":")
        geo, age = sid.split("|")
        ax.set_title(f"{geo}, {'all ages' if age == 'all' else 'age ' + age}", loc="left", fontsize=7.5)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=4))
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("per 100,000")
    save(fig, "fig_live.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    _, target = checked_latest(cfg)
    scores = pd.read_csv(repo_path("data/backtest/scores.csv.gz"))
    seasons_figure(target)
    coverage_figure(target)
    backtest_figure(scores)
    backtest_example_figure(target)
    importance_figure(target, cfg)
    live_figure(target, cfg)


if __name__ == "__main__":
    main()
