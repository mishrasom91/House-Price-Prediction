"""Load the trained pipeline and predict a sample house price."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "outputs" / "best_model.joblib"
DATA_PATH = ROOT / "data" / "train.csv"


def main():
    if not MODEL_PATH.exists():
        print("Model not found. Run `python src/train.py` first.")
        return
    if not DATA_PATH.exists():
        print("Dataset not found. See README.md.")
        return

    # A representative example: numeric columns use training medians;
    # categorical columns use their most common category.
    training = pd.read_csv(DATA_PATH).drop(columns=["SalePrice", "Id"], errors="ignore")
    sample = {}
    for col in training.columns:
        if pd.api.types.is_numeric_dtype(training[col]):
            sample[col] = training[col].median()
        else:
            modes = training[col].mode(dropna=True)
            sample[col] = modes.iloc[0] if not modes.empty else "Unknown"

    sample_df = pd.DataFrame([sample])
    model = joblib.load(MODEL_PATH)
    price = float(model.predict(sample_df)[0])
    print(f"Estimated sale price for the example property: ${price:,.2f}")
    print("Note: This uses median/common values as an example, not user-entered property details.")


if __name__ == "__main__":
    main()
