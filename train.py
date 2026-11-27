"""Train and evaluate house-price regression models."""
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train.csv"
OUTPUT_DIR = ROOT / "outputs"
REPORT_DIR = ROOT / "reports"
TARGET = "SalePrice"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        print("Download train.csv from the Kaggle link in README.md and place it in data/train.csv.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"\nDataset shape before cleaning: {df.shape}")
    print("\nMissing values (top 15 columns):")
    print(df.isnull().sum().sort_values(ascending=False).head(15))
    duplicate_count = int(df.duplicated().sum())
    print(f"\nDuplicate rows found: {duplicate_count}")
    df = df.drop_duplicates().copy()

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing. Check that you downloaded Kaggle train.csv.")

    df = df.dropna(subset=[TARGET])
    X = df.drop(columns=[TARGET, "Id"], errors="ignore")
    y = df[TARGET]

    # Correlation analysis (numeric features only; target included).
    corr = df.select_dtypes(include=np.number).corr(numeric_only=True)
    if TARGET in corr.columns:
        top_features = corr[TARGET].abs().sort_values(ascending=False).head(16).index
        plt.figure(figsize=(12, 9))
        sns.heatmap(corr.loc[top_features, top_features], cmap="coolwarm", center=0, annot=False)
        plt.title("Correlation Heatmap: Top Numeric Features")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=160)
        plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(y, kde=True)
    plt.title("Distribution of House Sale Prices")
    plt.xlabel("SalePrice")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "target_distribution.png", dpi=160)
    plt.close()

    numeric_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    print(f"\nTraining rows: {len(X_train)} | Testing rows: {len(X_test)}")
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=250, random_state=42, n_jobs=-1, min_samples_leaf=1
        ),
    }

    results = []
    fitted = {}
    for name, estimator in models.items():
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, predictions)
        rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
        r2 = r2_score(y_test, predictions)
        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        fitted[name] = (pipeline, predictions)
        print(f"\n{name}\n  MAE:  ${mae:,.2f}\n  RMSE: ${rmse:,.2f}\n  R²:   {r2:.4f}")

    metrics = pd.DataFrame(results).sort_values("RMSE")
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    best_name = metrics.iloc[0]["Model"]
    best_pipeline, best_predictions = fitted[best_name]
    joblib.dump(best_pipeline, OUTPUT_DIR / "best_model.joblib")

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.65)
    low = min(float(y_test.min()), float(best_predictions.min()))
    high = max(float(y_test.max()), float(best_predictions.max()))
    plt.plot([low, high], [low, high], "r--", label="Ideal prediction")
    plt.xlabel("Actual Sale Price")
    plt.ylabel("Predicted Sale Price")
    plt.title(f"Actual vs Predicted — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "actual_vs_predicted.png", dpi=160)
    plt.close()

    print("\nModel comparison:")
    print(metrics.to_string(index=False))
    print(f"\nBest model by test RMSE: {best_name}")
    print(f"Saved model: {OUTPUT_DIR / 'best_model.joblib'}")
    print(f"Saved metrics: {OUTPUT_DIR / 'metrics.csv'}")
    print(f"Saved charts in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
