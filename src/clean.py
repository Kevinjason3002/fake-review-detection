import pandas as pd
import os

# ===== File Paths (relative to project root) =====
input_file = os.path.join("data", "amazon_reviews.csv")
output_file = os.path.join("data", "clean_reviews.csv")
target_rows = 30000
# =================================================

def main():
    print("Loading dataset...")

    # Auto-detect CSV / Excel
    if input_file.endswith(".csv"):
        df = pd.read_csv(input_file)
    else:
        df = pd.read_excel(input_file)

    print(f"Original dataset size: {len(df)} rows")

    # Random sample to 20k rows
    df_small = df.sample(n=target_rows, random_state=42)
    print(f"Reduced dataset size: {len(df_small)} rows")

    # Save result
    if output_file.endswith(".csv"):
        df_small.to_csv(output_file, index=False)
    else:
        df_small.to_excel(output_file, index=False)

    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
