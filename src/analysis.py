from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import regression
import barclean
import charting
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FIGURES_DIR = Path(__file__).resolve().parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

def inital_analysis(df:pd.DataFrame) -> None:
    print("\n=== Initial analysis ===")
    print("Shape (rows, columns):", df.shape)
    print("Number of samples (rows, one per 311 request):", df.shape[0])
    #feature nums
    print("Number of features (columns):", len(df.columns))

    #feature names
    print("Feature names:")
    print(df.columns.tolist())
    print("Feature data types:")
    print(df.dtypes)

    #target variable is sancomplaintcoutn
    print("Target variable: sancompcount (smell-type 311 requests per grid cell)")
    print("It is not a raw column; it is derived per grid cell in build_cell_table()")
    #classification or regression task
    print("Task: regression (the target is a count, not a category)")

    #Regression


def load_data() -> pd.DataFrame: #loading compressed dataset as uncompressed doesn't fit in github
    return pd.read_csv(DATA_DIR / "311_City_Service_Requests_in_2025.csv.gz")


def load_alcdata() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "Alcohol_License_Business_Locations.csv")


def bar_counts(lic: pd.DataFrame) -> pd.DataFrame:
    return lic.groupby(["cell_x", "cell_y"]).size().to_frame("bars_total").reset_index()


SHAW_BOX = {"lon_min": -77.034, "lon_max": -77.019,
            "lat_min": 38.907, "lat_max": 38.916}


def shaw_mask(cells: pd.DataFrame) -> pd.Series:
    # A cell counts as Shaw if its centre falls inside the box
    lon = (cells["cell_x"] + 0.5) * 0.003
    lat = (cells["cell_y"] + 0.5) * 0.003
    return lon.between(SHAW_BOX["lon_min"], SHAW_BOX["lon_max"]) & \
           lat.between(SHAW_BOX["lat_min"], SHAW_BOX["lat_max"])


def shaw_licenses(lic: pd.DataFrame) -> pd.DataFrame:
    in_box = lic["LONGITUDE"].between(SHAW_BOX["lon_min"], SHAW_BOX["lon_max"]) & \
             lic["LATITUDE"].between(SHAW_BOX["lat_min"], SHAW_BOX["lat_max"])
    return lic.loc[in_box]


def add_neighbor_sum(counts: pd.DataFrame, col: str) -> pd.DataFrame: #Add <col>_nbr = sum of col over the 8 surrounding cells (smell/litter spills over edges)
    base = counts[["cell_x", "cell_y", col]]
    total = None
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted = base.assign(cell_x=base["cell_x"] - dx, cell_y=base["cell_y"] - dy)
            shifted = shifted.rename(columns={col: "v"})
            total = shifted if total is None else pd.concat([total, shifted])
    nbr = total.groupby(["cell_x", "cell_y"]).agg(**{f"{col}_nbr": ("v", "sum")}).reset_index()
    return counts.merge(nbr, on=["cell_x", "cell_y"], how="outer").fillna(0)


def add_bar_features(cells: pd.DataFrame, lic: pd.DataFrame) -> pd.DataFrame: #LEFT join so the sample stays the same 1,758 cells; no license => count 0
    counts = bar_counts(lic)
    # neighbor counts must be computed on the full license grid, then joined
    counts = add_neighbor_sum(counts, "bars_total")
    merged = cells.merge(counts, on=["cell_x", "cell_y"], how="left")
    bar_cols = [c for c in counts.columns if c not in ("cell_x", "cell_y")]
    merged[bar_cols] = merged[bar_cols].fillna(0)

    bars_total = merged["bars_total"].to_numpy()  # ndarray: type checker-friendly
    kept = int(bars_total.sum())
    print("\n=== Bar join ===")
    print(f"Licenses landing in a 311 cell: {kept} of {len(lic)}")
    print("  (the rest sit in cells with zero 311 requests of any kind)")
    print("Cells with >=1 license:", int((bars_total > 0).sum()), "of", len(merged))
    return merged




def explore_data(df:pd.DataFrame) -> None:
    print("\n=== Data exploration ===")
    #exploratory
    print("Shape (rows, columns):", df.shape)
    #descriptive stats
    print("\nDescriptive statistics (numeric columns):")
    print(df.describe())

    #min and max
    print("\nMinimum of each numeric column:")
    print(df.min(axis=0, numeric_only=True))
    print("\nMaximum of each numeric column:")
    print(df.max(axis=0, numeric_only=True))

    #averages
    print("\nMean of each numeric column:")
    print(df.mean(axis=0, numeric_only=True))
    dates = pd.to_datetime(df["ADDDATE"], utc=True, errors="coerce")
    print("\nRequest date range (ADDDATE):", dates.min(), "to", dates.max())

    #class counts
    print("\nClass counts")
    print("SERVICECODEDESCRIPTION:", df["SERVICECODEDESCRIPTION"].nunique(), "distinct values")
    print(df["SERVICECODEDESCRIPTION"].value_counts())
    print("\nWARD:", df["WARD"].nunique(), "distinct values")
    print(df["WARD"].value_counts())
    #missing value checks
    print("\nMissing value check")
    print(df.isna().sum())
    print("\nPercent missing per column:")
    print((df.isna().mean() * 100).round(2))
    print("\nColumns that are entirely empty:", df.columns[df.isna().all()].tolist())

def delve(df: pd.DataFrame,cg) -> None:
    # category ("class") counts for columns tied to the research questions
    print("\n=== Category counts for research-question columns ===")
    for col in cg:
        print(f"\n{col}: {df[col].nunique()} distinct values")
        counts = df[col].value_counts(dropna=False).head(15)
        percent = (counts / len(df) * 100).round(2)
        print(pd.DataFrame({"count": counts, "percent": percent}))

def visualization_filter(df: pd.DataFrame) -> list[str]:
    #generates charts.
    mask = df["SERVICETYPECODEDESCRIPTION"].str.contains("SWMA", na=False)
    san = df.loc[mask]
    swma = san  # all solid-waste requests, kept for the bar chart
    print("\n=== Solid-waste (SWMA) requests ===")
    print("SWMA rows:", len(san), f"({len(san) / len(df) * 100:.1f}% of all requests)")
    print(san["SERVICECODEDESCRIPTION"].value_counts())
    SMELL_TYPES = [
        "Trash Collection - Missed",
        "Illegal Dumping",
        "Sanitation Enforcement",
        "Dead Animal Collection",
        "Alley Cleaning",
        "Street Cleaning",
        "Rat Replacement Containers",
        "Public Space Litter Can-Collection",
    ] #narrow list that should proxy for the types of mess we find near bars, May also include abandonded bicycles...

    san = df.loc[df["SERVICECODEDESCRIPTION"].isin(SMELL_TYPES)]
    print("\n=== Smell-type requests (narrow list) ===")
    print("Smell-type rows:", len(san), f"({len(san) / len(df) * 100:.1f}% of all requests)")
    print(san["SERVICECODEDESCRIPTION"].value_counts())
    present = set(df["SERVICECODEDESCRIPTION"].unique())
    not_found = [t for t in SMELL_TYPES if t not in present]
    if not_found:
        print("WARNING: these smell types do not appear in the data:", not_found)

    #print(type(san))
    #same dataframe type
    #scatter_plot(san)
    #plot_top_request_types(swma)

    return SMELL_TYPES


def scatter_plot(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8,8))
    ax.scatter(df["LONGITUDE"],df["LATITUDE"],s=2,alpha=0.3)

    b = SHAW_BOX  # shared module-level box (also used by shaw_mask / shaw_licenses)
    in_shaw = df[
        df["LONGITUDE"].between(b["lon_min"], b["lon_max"])
        & df["LATITUDE"].between(b["lat_min"], b["lat_max"])
    ]
    print("\n=== Scatter plot ===")
    print("Points plotted:", len(df))
    print(
        "Points inside the Shaw box:", len(in_shaw),
        f"({len(in_shaw) / max(len(df), 1) * 100:.1f}% of points)",
    )
    ax.plot(
        [b["lon_min"], b["lon_max"], b["lon_max"], b["lon_min"], b["lon_min"]],
        [b["lat_min"], b["lat_min"], b["lat_max"], b["lat_max"], b["lat_min"]],
        color="green",
    )

    ax.set_title("Sanitation-type 311 requests, Washington DC, 2025")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    fig.savefig(FIGURES_DIR / "01_sanitation_map.png", dpi=160)
    plt.close(fig)
    print("Saved:", FIGURES_DIR / "01_sanitation_map.png")

def plot_top_request_types(df: pd.DataFrame) -> None:
    counts = df["SERVICECODEDESCRIPTION"].value_counts().head(10)
    print("\n=== Bar chart: top request types plotted ===")
    print(counts)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(counts.index.tolist(), counts.to_numpy())
    ax.invert_yaxis()  # largest bar on top

    ax.set_title("Top 10 solid-waste (SWMA) request types, 2025")
    ax.set_xlabel("Number of requests")
    ax.set_ylabel("Request type")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_top_request_types.png", dpi=160)
    plt.close(fig)
    print("Saved:", FIGURES_DIR / "02_top_request_types.png")

def build_cell_table(df: pd.DataFrame,smell_types: list[str]) -> pd.DataFrame:
    cell_x = (df["LONGITUDE"] // 0.003).astype(int)
    cell_y = (df["LATITUDE"] // 0.003).astype(int)
    is_smell = df["SERVICECODEDESCRIPTION"].isin(smell_types)

    cells = (
        pd.DataFrame({"cell_x": cell_x, "cell_y": cell_y, "is_smell": is_smell})
        .groupby(["cell_x", "cell_y"])["is_smell"]
        .agg(["sum", "size"])
        .reset_index()
    )
    cells["sancompcount"] = cells["sum"]
    cells["other_requests"] = cells["size"] - cells["sum"]

    print("\n=== Cell table (one row per grid cell) ===")
    print("Grid cells (samples for the model):", len(cells))
    print("Smell-type requests across all cells:", cells["sancompcount"].sum())
    print("Cells with zero smell-type requests:", (cells["sancompcount"] == 0).sum())
    print("\nTarget (sancompcount) distribution:")
    print(cells["sancompcount"].describe())
    print("\nFeature (other_requests) distribution:")
    print(cells["other_requests"].describe())
    return cells


def main():
    df = load_data()
    df2 = load_alcdata()

    # Exploration only; not needed for the final run
    """
    inital_analysis(df)
    explore_data(df)

    CATEGORY_COLUMNS = [
        "SERVICECODEDESCRIPTION",
        "SERVICETYPECODEDESCRIPTION",
        "WARD",
        "SERVICEORDERSTATUS",
        "PRIORITY",
        "ORGANIZATIONACRONYM",
    ]
    delve(df, CATEGORY_COLUMNS)
    #print(df2.groupby(["TYPE", "CLASS"]).size())
    """

    # Smell-type list for the cell table; also draws figures 01 and 02
    filtlist = visualization_filter(df)
    cells = build_cell_table(df, filtlist)  # one row per cell, has sancompcount

    # Bars: clean the licenses, then join onto the cells
    lic = barclean.clean_licenses(df2)
    cells = add_bar_features(cells, lic)  # adds bars_total and bars_total_nbr

    corr_cols = ["sancompcount"] + [c for c in cells.columns if c.startswith("bars_")]
    corr = cells.loc[:, corr_cols].corr()
    print("\nCorrelation with sancompcount:")
    print(corr["sancompcount"])

    # --- Shaw: filter AFTER the bar join so neighbour counts still include licenses just outside the box ---
    in_shaw = shaw_mask(cells)
    shaw = cells.loc[in_shaw]
    lic_shaw = shaw_licenses(lic)
    print(f"\nShaw box: {len(shaw)} of {len(cells)} cells, {len(lic_shaw)} licenses")
    #charting.plot_complaints_by_bar_count(shaw, FIGURES_DIR, "Shaw")
    charting.plot_bars_and_complaints_map(shaw, lic_shaw, FIGURES_DIR, "Shaw",
                                          cell_marker=3000, dot_marker=20)

    # --- Whole city ---
    #charting.plot_complaints_by_bar_count(cells, FIGURES_DIR, "DC")
    charting.plot_bars_and_complaints_map(cells, lic, FIGURES_DIR, "DC")
    charting.plot_decile_check(cells, FIGURES_DIR)

    # Models: whole city (80/20 split), then Shaw as a hold-out (train on the rest of DC)
    regression.run_model(cells, regression.BASE_FEATURES, "DC: old model")
    regression.run_model(cells, regression.BASE_FEATURES + regression.BAR_FEATURES, "DC: with bars")
    regression.run_holdout_area(cells, in_shaw, regression.BASE_FEATURES, "Shaw: old model")
    regression.run_holdout_area(cells, in_shaw, regression.BASE_FEATURES + regression.BAR_FEATURES,
                                "Shaw: with bars")


if __name__ == "__main__":
    main()
