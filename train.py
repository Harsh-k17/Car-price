from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def make_car_dataset(n_samples: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = ["Maruti", "Hyundai", "Tata", "Honda", "Toyota"]
    fuels = ["Petrol", "Diesel", "CNG"]
    transmissions = ["Manual", "Automatic"]

    brand = rng.choice(brands, size=n_samples, p=[0.28, 0.22, 0.22, 0.15, 0.13])
    fuel = rng.choice(fuels, size=n_samples, p=[0.55, 0.30, 0.15])
    transmission = rng.choice(transmissions, size=n_samples, p=[0.65, 0.35])
    year = rng.integers(2014, 2025, size=n_samples)
    km_driven = np.clip(
        rng.normal(loc=45000, scale=25000, size=n_samples) + (2025 - year) * 7000,
        5000,
        220000,
    ).round(-2)
    engine_cc = rng.choice([796, 998, 1197, 1498, 1998], size=n_samples)

    brand_base = {
        "Maruti": 5.2,
        "Hyundai": 6.4,
        "Tata": 6.6,
        "Honda": 7.2,
        "Toyota": 8.8,
    }
    base_price = np.array([brand_base[b] for b in brand])
    age = 2026 - year

    price_lakhs = (
        base_price
        + (engine_cc - 1000) * 0.0032
        + np.where(transmission == "Automatic", 1.3, 0.0)
        + np.where(fuel == "Diesel", 0.7, np.where(fuel == "CNG", 0.2, 0.0))
        - age * 0.55
        - (km_driven / 100000.0) * 1.1
        + rng.normal(0, 0.65, size=n_samples)
    )
    price_lakhs = np.clip(price_lakhs, 1.2, 28.0).round(2)

    df = pd.DataFrame(
        {
            "brand": brand,
            "fuel": fuel,
            "transmission": transmission,
            "year": year,
            "km_driven": km_driven,
            "engine_cc": engine_cc,
            "price_lakhs": price_lakhs,
        }
    )

    # Inject realistic missing values into ~4% of km_driven and engine_cc
    missing_km = rng.choice(n_samples, size=int(0.04 * n_samples), replace=False)
    missing_cc = rng.choice(n_samples, size=int(0.04 * n_samples), replace=False)
    df.loc[missing_km, "km_driven"] = np.nan
    df.loc[missing_cc, "engine_cc"] = np.nan
    return df


def main() -> None:
    df = make_car_dataset()
    X = df.drop(columns=["price_lakhs"])
    y = df["price_lakhs"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_cols = ["year", "km_driven", "engine_cc"]
    categorical_cols = ["brand", "fuel", "transmission"]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )

    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        max_depth=6,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    print(f"Test MAE: ₹{mae:.2f} Lakhs | Test R²: {r2:.3f}")

    out_path = Path(__file__).resolve().parent / "car_price_model.joblib"
    joblib.dump(
        {
            "pipeline": pipeline,
            "mae": float(mae),
            "r2": float(r2),
            "brands": sorted(df["brand"].unique().tolist()),
            "fuels": sorted(df["fuel"].unique().tolist()),
            "transmissions": sorted(df["transmission"].unique().tolist()),
        },
        out_path,
    )
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()