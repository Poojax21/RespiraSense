"""
================================================================
dataset/clean_dataset.py — Data Cleaning & Exploration
================================================================
This script:
  1. Loads the raw dataset
  2. Inspects it for problems
  3. Cleans it (handles missing values, duplicates, etc.)
  4. Performs Exploratory Data Analysis (EDA)
  5. Saves the final clean version

HOW TO RUN:
  python dataset/clean_dataset.py

WHY DATA CLEANING MATTERS:
  "Garbage in, garbage out."
  If the training data has errors, the AI predictions will be wrong.
  Cleaning ensures our Bayesian model learns from good data.
================================================================
"""

import pandas as pd
import numpy as np
import os

# ================================================================
# STEP 1 — LOAD THE DATASET
# ================================================================
def load_dataset(path: str) -> pd.DataFrame:
    """Load CSV and show basic info"""
    print(f"Loading dataset from: {path}")
    df = pd.read_csv(path)
    print(f"✓ Loaded {len(df)} rows × {len(df.columns)} columns")
    return df


# ================================================================
# STEP 2 — INSPECT THE DATASET
# ================================================================
def inspect_dataset(df: pd.DataFrame):
    """Print a full inspection report of the dataset"""
    print("\n" + "=" * 50)
    print("DATASET INSPECTION REPORT")
    print("=" * 50)

    print(f"\n📐 Shape: {df.shape[0]} rows × {df.shape[1]} columns")

    print("\n📋 Column Data Types:")
    print("-" * 35)
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique = df[col].nunique()
        print(f"  {col:<25} {dtype:<10} ({unique} unique values)")

    print("\n🔍 Missing Values:")
    print("-" * 35)
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✓ No missing values found!")
    else:
        for col, count in missing[missing > 0].items():
            pct = (count / len(df)) * 100
            print(f"  {col:<25} {count} missing ({pct:.1f}%)")

    print("\n🔁 Duplicate Rows:")
    print("-" * 35)
    dupes = df.duplicated().sum()
    print(f"  {dupes} duplicate rows found")

    print("\n📊 Disease Distribution:")
    print("-" * 35)
    counts = df["Disease"].value_counts()
    total = len(df)
    for disease, count in counts.items():
        pct = (count / total) * 100
        bar = "█" * int(pct / 2)
        print(f"  {disease:<15} {count:>4} ({pct:>5.1f}%)  {bar}")

    print("\n📈 Symptom Statistics (mean = prevalence rate):")
    print("-" * 35)
    symptom_cols = [c for c in df.columns if c != "Disease"]
    stats = df[symptom_cols].describe().round(3)
    print(stats.loc[["mean", "std", "min", "max"]].to_string())


# ================================================================
# STEP 3 — CLEAN THE DATASET
# ================================================================
def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps and return the clean DataFrame.

    Cleaning steps:
      1. Remove duplicate rows
      2. Handle missing values
      3. Ensure symptom columns are binary (0 or 1)
      4. Validate disease labels
      5. Reset index
    """
    print("\n" + "=" * 50)
    print("CLEANING STEPS")
    print("=" * 50)

    original_len = len(df)

    # ── Step 1: Remove duplicates ────────────────────────────
    df = df.drop_duplicates()
    removed = original_len - len(df)
    print(f"\n✓ Step 1 — Removed {removed} duplicate rows")
    print(f"           Remaining: {len(df)} rows")

    # ── Step 2: Handle missing values ────────────────────────
    # For symptom columns: fill missing with 0 (symptom absent)
    symptom_cols = [c for c in df.columns if c != "Disease"]
    missing_before = df[symptom_cols].isnull().sum().sum()
    df[symptom_cols] = df[symptom_cols].fillna(0)
    print(f"\n✓ Step 2 — Filled {missing_before} missing symptom values with 0")

    # Drop rows where Disease label is missing
    missing_disease = df["Disease"].isnull().sum()
    df = df.dropna(subset=["Disease"])
    print(f"           Dropped {missing_disease} rows with missing Disease label")

    # ── Step 3: Ensure binary symptom values (0 or 1 only) ──
    invalid_count = 0
    for col in symptom_cols:
        # Check for values that aren't 0 or 1
        invalid = ~df[col].isin([0, 1])
        invalid_count += invalid.sum()
        # Clip to 0-1 range and round
        df[col] = df[col].clip(0, 1).round().astype(int)

    print(f"\n✓ Step 3 — Fixed {invalid_count} non-binary symptom values")

    # ── Step 4: Validate disease labels ─────────────────────
    valid_diseases = [
        "Pneumonia", "Influenza", "Asthma", "COVID-19",
        "Bronchitis", "Tuberculosis", "Common Cold"
    ]
    invalid_labels = ~df["Disease"].isin(valid_diseases)
    removed_invalid = invalid_labels.sum()
    df = df[~invalid_labels]
    print(f"\n✓ Step 4 — Removed {removed_invalid} rows with invalid disease labels")

    # ── Step 5: Reset index ──────────────────────────────────
    df = df.reset_index(drop=True)
    print(f"\n✓ Step 5 — Index reset. Final shape: {df.shape}")

    print(f"\n✅ Cleaning complete!")
    print(f"   Original rows: {original_len}")
    print(f"   Clean rows:    {len(df)}")
    print(f"   Removed:       {original_len - len(df)}")

    return df


# ================================================================
# STEP 4 — EXPLORATORY DATA ANALYSIS (EDA)
# ================================================================
def eda_report(df: pd.DataFrame):
    """
    Exploratory Data Analysis — understand the data deeply.
    Shows correlations, symptom patterns per disease, etc.
    """
    print("\n" + "=" * 50)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 50)

    symptom_cols = [c for c in df.columns if c not in ["Disease", "Disease_Code"]]

    # ── Symptom prevalence per disease ───────────────────────
    print("\n📊 Symptom Prevalence per Disease (%):")
    print("-" * 50)

    grouped = df.groupby("Disease")[symptom_cols].mean() * 100
    print(grouped.round(1).to_string())

    # ── Most distinctive symptoms per disease ────────────────
    print("\n\n🔑 Most Distinctive Symptom per Disease:")
    print("-" * 40)
    for disease in df["Disease"].unique():
        disease_data = df[df["Disease"] == disease][symptom_cols].mean()
        other_data   = df[df["Disease"] != disease][symptom_cols].mean()
        diff = disease_data - other_data
        top_symptom = diff.idxmax()
        top_val = diff.max()
        print(f"  {disease:<15} → {top_symptom:<25} (+{top_val*100:.1f}% vs others)")

    # ── Symptom co-occurrence ─────────────────────────────────
    print("\n\n🔗 High Symptom Co-occurrence Pairs:")
    print("-" * 40)
    corr = df[symptom_cols].corr()
    # Find pairs with correlation > 0.3
    pairs = []
    for i in range(len(symptom_cols)):
        for j in range(i+1, len(symptom_cols)):
            c = corr.iloc[i, j]
            if abs(c) > 0.25:
                pairs.append((symptom_cols[i], symptom_cols[j], c))

    pairs.sort(key=lambda x: abs(x[2]), reverse=True)
    for s1, s2, c in pairs[:8]:
        direction = "↑" if c > 0 else "↓"
        print(f"  {s1:<25} ↔ {s2:<25}  {direction} {c:.3f}")


# ================================================================
# STEP 5 — SAVE CLEAN DATASET
# ================================================================
def save_clean(df: pd.DataFrame):
    """Save the final cleaned dataset"""
    os.makedirs("dataset/cleaned_data", exist_ok=True)

    # Save main cleaned file
    path = "dataset/cleaned_data/respiratory_cleaned.csv"
    df.to_csv(path, index=False)
    print(f"\n✓ Saved cleaned dataset: {path}")

    # Save encoded version (Disease → integer)
    diseases = sorted(df["Disease"].unique())
    disease_map = {d: i for i, d in enumerate(diseases)}
    df_enc = df.copy()
    df_enc["Disease_Code"] = df_enc["Disease"].map(disease_map)
    enc_path = "dataset/cleaned_data/respiratory_encoded.csv"
    df_enc.to_csv(enc_path, index=False)
    print(f"✓ Saved encoded dataset: {enc_path}")

    # Save disease label mapping
    map_path = "dataset/cleaned_data/disease_mapping.csv"
    pd.DataFrame(list(disease_map.items()),
                 columns=["Disease", "Code"]).to_csv(map_path, index=False)
    print(f"✓ Saved disease mapping:  {map_path}")

    return path


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("RespiraSense AI — Data Cleaning & EDA")
    print("=" * 50)

    RAW_PATH = "dataset/raw_data/respiratory_symptoms.csv"

    # Check if raw data exists, generate if not
    if not os.path.exists(RAW_PATH):
        print("Raw dataset not found. Generating it first...")
        import subprocess
        subprocess.run(["python", "dataset/generate_dataset.py"])

    # Run the pipeline
    df = load_dataset(RAW_PATH)
    inspect_dataset(df)
    df_clean = clean_dataset(df)
    eda_report(df_clean)
    save_clean(df_clean)

    print("\n" + "=" * 50)
    print("✅ Phase 3 Complete!")
    print("=" * 50)
    print("Dataset is clean and ready for the AI model.")
    print("Next: Phase 4 — Database Setup (python database/schema.sql)")
