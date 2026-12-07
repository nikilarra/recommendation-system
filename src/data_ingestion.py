import pandas as pd

def load_data(path="artifacts/data/ecommerce_recommendation_interactions.csv"):
    df = pd.read_csv(path)

    # Check for missing values
    missing_summary = df.isnull().sum()
    print("🔍 Missing values per column:\n", missing_summary)

    # Check for duplicates
    duplicate_count = df.duplicated().sum()
    print(f"🔍 Duplicate rows: {duplicate_count}")

    # Optionally drop duplicates
    if duplicate_count > 0:
        df = df.drop_duplicates()
        print("✅ Duplicates removed")

    # Optionally fill missing numeric values with median
    if missing_summary.sum() > 0:
        for col in df.columns:
            if df[col].dtype.kind in "biufc":  # numeric
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna("Unknown")
        print("✅ Missing values handled")

    return df
