from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

CELL = 0.003  # degrees; same grid as build_cell_table in analysis.py


SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"    # 311 complaints
ORANGE = "#eb6834"  # alcohol licenses
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", ["#eef4fc", BLUE, "#0d3a73"])


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def plot_complaints_by_bar_count(cells: pd.DataFrame, out_dir: Path, label: str = "DC") -> None:
    """Box plot: smell-type complaints per cell, grouped by number of licenses in the cell.
    `label` names the area ("DC" or "Shaw") in the title and file name."""
    bars = cells["bars_total"].to_numpy()
    groups = [("0", bars == 0), ("1", bars == 1), ("2-3", (bars >= 2) & (bars <= 3)), ("4+", bars >= 4)]
    data = [cells.loc[mask, "sancompcount"].to_numpy() for _, mask in groups]
    labels = [f"{name}\n(n={len(d)} cells)" for (name, _), d in zip(groups, data)]

    print(f"\n=== {label}: complaints per cell by number of licenses in the cell ===")
    for (name, _), d in zip(groups, data):
        if len(d) == 0:
            print(f"{name:>4} licenses: n=   0")
        else:
            print(f"{name:>4} licenses: n={len(d):4d}  median={np.median(d):.0f}  mean={d.mean():.1f}")

    fig, ax = plt.subplots(figsize=(8, 5), facecolor=SURFACE)
    ax.boxplot(
        data, tick_labels=labels, patch_artist=True, widths=0.5,
        boxprops={"facecolor": BLUE, "alpha": 0.35, "edgecolor": BLUE, "linewidth": 1.2},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": BLUE}, capprops={"color": BLUE},
        flierprops={"marker": "o", "markersize": 3, "markerfacecolor": BLUE,
                    "markeredgecolor": "none", "alpha": 0.4},
    )
    ax.set_title(f"{label}: smell-type 311 requests per cell, by number of alcohol licenses in the cell")
    ax.set_xlabel("Alcohol licenses in the cell")
    ax.set_ylabel("Smell-type requests per cell (2025)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    fig.tight_layout()
    path = out_dir / f"03_complaints_by_bar_count_{label.lower()}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("Saved:", path)


def plot_bars_and_complaints_map(cells: pd.DataFrame, lic: pd.DataFrame, out_dir: Path,
                                 label: str = "DC", cell_marker: int = 14, dot_marker: int = 5) -> None:
    """Map: complaints per cell (shaded) with alcohol license locations on top.
    For a zoomed area such as Shaw, pass larger cell_marker / dot_marker sizes."""
    shaw = {"lon_min": -77.034, "lon_max": -77.019, "lat_min": 38.907, "lat_max": 38.916}
    lon = (cells["cell_x"].to_numpy() + 0.5) * CELL
    lat = (cells["cell_y"].to_numpy() + 0.5) * CELL
    counts = cells["sancompcount"].to_numpy()
    vmax = float(np.percentile(counts, 95))  # skewed: cap the colour scale so it stays readable

    fig, ax = plt.subplots(figsize=(8, 8), facecolor=SURFACE)
    sc = ax.scatter(lon, lat, c=counts, cmap=SEQ_BLUE, vmin=0, vmax=vmax, marker="s",
                    s=cell_marker, linewidths=0)
    ax.scatter(lic["LONGITUDE"], lic["LATITUDE"], s=dot_marker, color=ORANGE, alpha=0.7,
               edgecolors="none", label="Alcohol license")
    ax.plot(
        [shaw["lon_min"], shaw["lon_max"], shaw["lon_max"], shaw["lon_min"], shaw["lon_min"]],
        [shaw["lat_min"], shaw["lat_min"], shaw["lat_max"], shaw["lat_max"], shaw["lat_min"]],
        color=INK, linewidth=1.5, label="Shaw box",
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Smell-type requests per cell (colour capped at 95th percentile)", color=INK_2)
    cbar.ax.tick_params(colors=INK_2)

    ax.set_title(f"{label}: smell-type 311 requests and alcohol licenses")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, labelcolor=INK_2)
    _style(ax)
    fig.tight_layout()
    path = out_dir / f"04_bars_and_complaints_map_{label.lower()}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print("Saved:", path)


def plot_decile_check(cells: pd.DataFrame, out_dir: Path, n_boot: int = 1000) -> None:
    # Final check: ten volume bands (deciles) instead of five, with 95% intervals,
    # plus a second panel showing whether licensed cells are busier within a band.
    # Citywide only: Shaw has too few cells to split into deciles.
    rng = np.random.default_rng(42)
    band = pd.Series(pd.qcut(cells["other_requests"], 10, labels=False, duplicates="drop"),
                     index=cells.index)
    has_bar = cells["bars_total"] > 0
    n_bands = band.nunique()

    def median_with_ci(values: np.ndarray) -> tuple[float, float, float]:
        # Resample the cells with replacement to see how much the median could move by chance
        if len(values) < 5:  # too few cells to say anything
            return np.nan, np.nan, np.nan
        meds = [np.median(rng.choice(values, size=len(values))) for _ in range(n_boot)]
        return float(np.median(values)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))

    rows = []
    for b in range(n_bands):
        for licensed in (False, True):
            in_group = (band == b) & (has_bar == licensed)
            sub = cells.loc[in_group]
            med, lo, hi = median_with_ci(sub.loc[:, "sancompcount"].to_numpy())
            rows.append({"band": b, "licensed": licensed, "n": len(sub), "median": med, "lo": lo,
                         "hi": hi, "median_volume": sub.loc[:, "other_requests"].median()})
    res = pd.DataFrame(rows)

    print("\n=== Decile check: median smell-type requests, with vs. without a license ===")
    print(res.round(1).to_string(index=False))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    x = np.arange(n_bands)
    for licensed, label, offset in [(False, "No license", -0.12), (True, "License", 0.12)]:
        g = res[res["licensed"] == licensed]
        err = [g["median"] - g["lo"], g["hi"] - g["median"]]
        ax1.errorbar(x + offset, g["median"], yerr=err, fmt="o", capsize=3, label=label)
        ax2.plot(x + offset, g["median_volume"], "o-", label=label)

    ax1.set_title("Smell-type requests at similar request volume (median, 95% interval)")
    ax1.set_ylabel("Median smell-type requests per cell")
    ax1.legend()
    ax2.set_title("Are licensed cells busier within the same band?")
    ax2.set_yscale("log")
    ax2.set_ylabel("Median other requests (log scale)")
    ax2.set_xlabel("Request-volume decile (cells without / with a license)")

    counts = res.pivot(index="band", columns="licensed", values="n")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{b + 1}\n({counts.loc[b, False]}/{counts.loc[b, True]})" for b in range(n_bands)])
    fig.tight_layout()
    fig.savefig(out_dir / "06_decile_check.png", dpi=160)
    plt.close(fig)
    print("Saved:", out_dir / "06_decile_check.png")
