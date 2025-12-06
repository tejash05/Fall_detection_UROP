"""
preprocess.py
--------------
Optimized data loading, cleaning, and merging for UR Fall Detection Dataset (URFD).
"""

import pandas as pd
from pathlib import Path

def load_and_prepare_data(raw_dir: str, save_dir: str) -> pd.DataFrame:
    """
    Loads urfall-cam0-falls.csv and urfall-cam0-adls.csv, cleans columns,
    merges them with class labels, and saves the processed dataset.
    
    Parameters:
        raw_dir (str): Path to the 'data/raw' folder.
        save_dir (str): Path to the 'data/processed' folder.
    
    Returns:
        pd.DataFrame: Cleaned and merged dataset.
    """
    raw_path = Path(raw_dir)
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # Load both CSVs efficiently (low_memory=False avoids dtype issues)
    df_fall = pd.read_csv(raw_path / "urfall-cam0-falls.csv", low_memory=False)
    df_adl  = pd.read_csv(raw_path / "urfall-cam0-adls.csv", low_memory=False)

    # Rename columns with proper labels (based on URFD paper documentation)
    columns = [
        "sequence", "frame", "label",
        "HeightWidthRatio", "MajorMinorRatio",
        "BoundingBoxOccupancy", "MaxStdXZ",
        "HHmaxRatio", "H", "D", "P40"
    ]
    df_fall.columns = columns
    df_adl.columns = columns

    # Assign binary classes (1 = fall, 0 = ADL)
    df_fall["class"] = 1
    df_adl["class"]  = 0

    # Combine datasets (optimized concatenation)
    df_all = pd.concat([df_fall, df_adl], ignore_index=True)

    # Drop unnecessary identifiers if not needed for ML
    df_all = df_all.drop(columns=["sequence", "frame"], errors="ignore")

    # Remove duplicate rows (if any)
    df_all = df_all.drop_duplicates().reset_index(drop=True)

    # Optimize numeric data types (downcast floats and ints)
    for col in df_all.columns:
        if col != 'class':  # Skip the class column
            try:
                df_all[col] = pd.to_numeric(df_all[col], downcast="float")
            except (ValueError, TypeError):
                pass  # Keep non-numeric columns as-is

    # Save processed dataset
    processed_file = save_path / "merged_dataset.csv"
    df_all.to_csv(processed_file, index=False)

    print(f"✅ Processed dataset saved at: {processed_file}")
    print(f"📊 Total samples: {len(df_all)} | Features: {df_all.shape[1] - 1} | Classes: {df_all['class'].nunique()}")
    return df_all


# Run script directly (if executed standalone)
if __name__ == "__main__":
    load_and_prepare_data(
        raw_dir="../data/raw",
        save_dir="../data/processed"
    )
