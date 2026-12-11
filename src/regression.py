import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

TARGET = "sancompcount"
SEED = 42
BASE_FEATURES = ["other_requests"]
BAR_FEATURES = ["bars_total", "bars_total_nbr"]  # bars in the cell, bars in the 8 surrounding cells


def run_model(cells: pd.DataFrame, features: list[str] = BASE_FEATURES, label: str = "Model") -> None:
    """Linear regression on `features`, scored once on a held-out 20% test set."""
    X = cells.loc[:, features]
    y = cells.loc[:, TARGET]

    # Same 80/20 split every time (random_state=42), so models are comparable
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # Fit on all training data, score once on the held-out test data
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    print(f"\n--- {label}: features = {features} ---")
    print("Test baseline MAE:", mean_absolute_error(y_test, baseline_predictions))
    print("Test baseline R^2:", r2_score(y_test, baseline_predictions))
    print("Test MAE:", mean_absolute_error(y_test, predictions))
    print("Test R^2:", r2_score(y_test, predictions))
    print("Intercept:", model.intercept_)
    for name, coef in zip(features, model.coef_):
        print(f"Coefficient {name}: {coef:.4f}")


def run_holdout_area(cells: pd.DataFrame, area_mask: pd.Series,
                     features: list[str] = BASE_FEATURES, label: str = "Model") -> None:
    """Train on every cell OUTSIDE the area, then predict the cells inside it."""
    train = cells.loc[~area_mask]
    test = cells.loc[area_mask]
    X_train, y_train = train.loc[:, features], train.loc[:, TARGET]
    X_test, y_test = test.loc[:, features], test.loc[:, TARGET]

    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    print(f"\n--- {label}: trained on {len(train)} cells, tested on {len(test)} cells ---")
    print("Test baseline MAE:", mean_absolute_error(y_test, baseline_predictions))
    print("Test baseline R^2:", r2_score(y_test, baseline_predictions))
    print("Test MAE:", mean_absolute_error(y_test, predictions))
    print("Test R^2:", r2_score(y_test, predictions))
    for name, coef in zip(features, model.coef_):
        print(f"Coefficient {name}: {coef:.4f}")
