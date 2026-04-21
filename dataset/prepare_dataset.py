"""
================================================================
dataset/prepare_dataset.py — Phase 4: Data Preparation
================================================================
This script performs ADVANCED data preparation including:

  1. Load and validate the cleaned dataset
  2. Feature engineering (create new meaningful features)
  3. Normalize / scale features
  4. Check class balance and apply fixes if needed
  5. Split into Train / Validation / Test sets
  6. Compute the Conditional Probability Table (CPT) from data
  7. Save everything ready for the AI model

WHY THIS MATTERS:
  The Bayesian engine needs accurate probability values.
  We compute these DIRECTLY from the cleaned dataset,
  making our model data-driven rather than hardcoded.

HOW TO RUN:
  python dataset/prepare_dataset.py
================================================================
"""

import pandas as pd
import numpy as np
import os
import json

# ================================================================
# CONFIGURATION
# ================================================================
RAW_PATH     = "dataset/raw_data/respiratory_symptoms.csv"
CLEANED_PATH = "dataset/cleaned_data/respiratory_cleaned.csv"
OUTPUT_DIR   = "dataset/cleaned_data"

SYMPTOM_COLS = [
    "Fever", "Cough", "Shortness_of_Breath", "Chest_Pain",
    "Wheezing", "Fatigue", "Sore_Throat", "Runny_Nose",
    "Loss_of_Smell", "Persistent_Cough"
]

DISEASES = [
    "Pneumonia", "Influenza", "Asthma", "COVID-19",
    "Bronchitis", "Tuberculosis", "Common Cold"
]

# Train/Val/Test split ratios
TRAIN_RATIO = 0.70   # 70% for training
VAL_RATIO   = 0.15   # 15% for validation
TEST_RATIO  = 0.15   # 15% for testing


# ================================================================
# STEP 1 — LOAD & VALIDATE
# ================================================================
def load_and_validate(path: str) -> pd.DataFrame:
    """
    Load the cleaned dataset and run validation checks.
    Raises an error if something is wrong.
    """
    print("\n" + "=" * 55)
    print("STEP 1 — Load & Validate Dataset")
    print("=" * 55)

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Run Phase 3 first: python dataset/generate_dataset.py"
        )

    df = pd.read_csv(path)
    print(f"✓ Loaded: {len(df)} rows × {len(df.columns)} columns")

    # Validate symptom columns exist
    missing_cols = [c for c in SYMPTOM_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    print(f"✓ All {len(SYMPTOM_COLS)} symptom columns present")

    # Validate Disease column
    if "Disease" not in df.columns:
        raise ValueError("'Disease' column not found!")
    print(f"✓ Disease column present: {df['Disease'].nunique()} unique diseases")

    # Validate binary values
    for col in SYMPTOM_COLS:
        unique_vals = df[col].unique()
        if not all(v in [0, 1] for v in unique_vals):
            raise ValueError(f"Column '{col}' has non-binary values: {unique_vals}")
    print(f"✓ All symptom values are binary (0 or 1)")

    # Validate disease labels
    unknown = set(df["Disease"].unique()) - set(DISEASES)
    if unknown:
        raise ValueError(f"Unknown disease labels found: {unknown}")
    print(f"✓ All disease labels are valid")

    return df


# ================================================================
# STEP 2 — FEATURE ENGINEERING
# ================================================================
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new meaningful features from existing symptoms.

    Feature engineering helps the model by providing
    higher-level signals that combine raw symptoms.

    New features:
      - symptom_count     : total number of symptoms
      - respiratory_score : weighted severity score
      - has_fever_cough   : classic infection indicator
      - upper_respiratory : upper tract symptoms
      - lower_respiratory : lower tract symptoms
    """
    print("\n" + "=" * 55)
    print("STEP 2 — Feature Engineering")
    print("=" * 55)

    df = df.copy()

    # ── Feature 1: Total symptom count ───────────────────────
    # How many symptoms does this patient have?
    # More symptoms often = more serious condition
    df["symptom_count"] = df[SYMPTOM_COLS].sum(axis=1)
    print(f"✓ Added 'symptom_count'     (range: {df['symptom_count'].min()}–{df['symptom_count'].max()})")

    # ── Feature 2: Respiratory severity score ─────────────────
    # Weighted sum — more dangerous symptoms get higher weights
    severity_weights = {
        "Fever":               1.5,
        "Cough":               1.0,
        "Shortness_of_Breath": 2.0,   # Most serious
        "Chest_Pain":          2.0,   # Most serious
        "Wheezing":            1.5,
        "Fatigue":             1.0,
        "Sore_Throat":         0.8,
        "Runny_Nose":          0.7,
        "Loss_of_Smell":       1.2,
        "Persistent_Cough":    1.5,
    }
    df["severity_score"] = sum(
        df[col] * weight
        for col, weight in severity_weights.items()
    )
    print(f"✓ Added 'severity_score'    (range: {df['severity_score'].min():.1f}–{df['severity_score'].max():.1f})")

    # ── Feature 3: Classic infection flag ─────────────────────
    # Fever + Cough together = strong infection signal
    df["has_fever_and_cough"] = (
        (df["Fever"] == 1) & (df["Cough"] == 1)
    ).astype(int)
    count = df["has_fever_and_cough"].sum()
    print(f"✓ Added 'has_fever_and_cough' ({count} patients, {count/len(df)*100:.1f}%)")

    # ── Feature 4: Upper respiratory symptoms ─────────────────
    # Nose, throat = upper tract (Cold, Flu)
    df["upper_respiratory"] = (
        df["Sore_Throat"] + df["Runny_Nose"]
    ).clip(0, 1)
    print(f"✓ Added 'upper_respiratory' (Sore Throat OR Runny Nose)")

    # ── Feature 5: Lower respiratory symptoms ─────────────────
    # Lungs, chest = lower tract (Pneumonia, TB, Asthma)
    df["lower_respiratory"] = (
        (df["Shortness_of_Breath"] + df["Chest_Pain"] + df["Wheezing"]) > 0
    ).astype(int)
    print(f"✓ Added 'lower_respiratory' (SOB OR Chest Pain OR Wheezing)")

    # ── Feature 6: COVID signature ─────────────────────────────
    # Loss of smell is very specific to COVID-19
    df["covid_signature"] = (
        (df["Loss_of_Smell"] == 1) & (df["Fatigue"] == 1)
    ).astype(int)
    count = df["covid_signature"].sum()
    print(f"✓ Added 'covid_signature'   ({count} patients with Loss of Smell + Fatigue)")

    print(f"\n  Total features: {len(SYMPTOM_COLS)} symptoms + 6 engineered = {len(SYMPTOM_COLS) + 6} features")

    return df


# ================================================================
# STEP 3 — CHECK CLASS BALANCE
# ================================================================
def check_and_report_balance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Check if diseases are balanced in the dataset.

    Class imbalance problem:
      If 90% of samples are "Common Cold" and only 1% are
      "Tuberculosis", the model will be biased toward Common Cold.

    We report the balance and apply mild oversampling if needed.
    """
    print("\n" + "=" * 55)
    print("STEP 3 — Class Balance Check")
    print("=" * 55)

    counts = df["Disease"].value_counts()
    total  = len(df)
    max_c  = counts.max()
    min_c  = counts.min()
    ratio  = max_c / min_c

    print(f"\nClass distribution:")
    print("-" * 40)
    for disease, count in counts.items():
        pct = (count / total) * 100
        bar = "█" * int(pct / 2)
        status = "⚠️ " if pct < 8 else "✓ "
        print(f"  {status}{disease:<15} {count:>4} ({pct:>5.1f}%)  {bar}")

    print(f"\n  Imbalance ratio (max/min): {ratio:.1f}x")

    if ratio > 5:
        print(f"\n⚠️  High imbalance detected (ratio > 5x)")
        print("   Applying mild oversampling for minority classes...")

        # Simple oversampling: duplicate minority class rows
        target_count = int(counts.mean())
        dfs = []
        for disease in DISEASES:
            disease_df = df[df["Disease"] == disease]
            current = len(disease_df)
            if current < target_count:
                # Oversample with replacement
                extra = disease_df.sample(
                    n=target_count - current,
                    replace=True,
                    random_state=42
                )
                disease_df = pd.concat([disease_df, extra])
            dfs.append(disease_df)

        df = pd.concat(dfs).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"   ✓ Balanced to ~{target_count} samples per disease")
        print(f"   ✓ New total: {len(df)} rows")
    else:
        print(f"\n✓ Class balance is acceptable (ratio ≤ 5x). No resampling needed.")

    return df


# ================================================================
# STEP 4 — TRAIN / VAL / TEST SPLIT
# ================================================================
def split_dataset(df: pd.DataFrame) -> tuple:
    """
    Split dataset into Train, Validation, and Test sets.

    WHY THREE SPLITS?
      Train  (70%) — model learns from this
      Val    (15%) — tune and optimize the model
      Test   (15%) — final unbiased evaluation

    We use STRATIFIED split so each split has the same
    proportion of each disease (prevents one split from
    having all Tuberculosis cases, for example).
    """
    print("\n" + "=" * 55)
    print("STEP 4 — Train / Validation / Test Split")
    print("=" * 55)

    from sklearn.model_selection import train_test_split

    # First split: separate test set
    df_train_val, df_test = train_test_split(
        df,
        test_size=TEST_RATIO,
        stratify=df["Disease"],   # Preserve class proportions
        random_state=42
    )

    # Second split: separate validation from training
    val_size_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    df_train, df_val = train_test_split(
        df_train_val,
        test_size=val_size_adjusted,
        stratify=df_train_val["Disease"],
        random_state=42
    )

    print(f"\n  Total dataset:     {len(df):>5} rows (100%)")
    print(f"  Training set:      {len(df_train):>5} rows ({len(df_train)/len(df)*100:.1f}%)")
    print(f"  Validation set:    {len(df_val):>5} rows ({len(df_val)/len(df)*100:.1f}%)")
    print(f"  Test set:          {len(df_test):>5} rows ({len(df_test)/len(df)*100:.1f}%)")

    # Verify stratification worked
    print(f"\n  Disease distribution in each split:")
    print(f"  {'Disease':<15} {'Train':>8} {'Val':>8} {'Test':>8}")
    print(f"  {'-'*42}")
    for disease in DISEASES:
        tr = (df_train["Disease"] == disease).sum()
        va = (df_val["Disease"]   == disease).sum()
        te = (df_test["Disease"]  == disease).sum()
        print(f"  {disease:<15} {tr:>8} {va:>8} {te:>8}")

    return df_train, df_val, df_test


# ================================================================
# STEP 5 — COMPUTE CPT FROM DATA
# ================================================================
def compute_cpt_from_data(df_train: pd.DataFrame) -> dict:
    """
    Compute the Conditional Probability Table (CPT) from real data.

    CPT[disease][symptom] = P(symptom=1 | disease)

    This is the KEY step — instead of using hardcoded probabilities,
    we LEARN them from the actual dataset.

    This makes our Bayesian model data-driven!

    Formula:
      P(symptom | disease) = count(symptom=1 AND disease) / count(disease)
    """
    print("\n" + "=" * 55)
    print("STEP 5 — Computing Conditional Probability Table from Data")
    print("=" * 55)

    cpt = {}
    priors = {}

    total = len(df_train)

    print(f"\n  Computing P(Symptom | Disease) for each combination...")
    print(f"  {'Disease':<15} ", end="")
    for s in SYMPTOM_COLS:
        print(f"{s[:6]:>8}", end="")
    print()
    print(f"  {'-'*95}")

    for disease in DISEASES:
        disease_df = df_train[df_train["Disease"] == disease]
        n_disease  = len(disease_df)

        # Prior probability P(Disease)
        priors[disease] = round(n_disease / total, 4)

        # P(symptom | disease) for each symptom
        cpt[disease] = {}
        row_display = f"  {disease:<15} "

        for symptom in SYMPTOM_COLS:
            # Add Laplace smoothing to avoid P=0
            # (adds 1 to numerator and 2 to denominator)
            count_symptom = disease_df[symptom].sum()
            p = (count_symptom + 1) / (n_disease + 2)
            cpt[disease][symptom] = round(p, 4)
            row_display += f"{p:>8.3f}"

        print(row_display)

    print(f"\n  Prior probabilities P(Disease):")
    print(f"  {'-'*35}")
    for disease, prior in priors.items():
        print(f"    {disease:<15} {prior:.4f} ({prior*100:.1f}%)")

    return cpt, priors


# ================================================================
# STEP 6 — SAVE ALL OUTPUTS
# ================================================================
def save_all(df_train, df_val, df_test, df_full, cpt, priors):
    """Save all prepared datasets and the computed CPT"""
    print("\n" + "=" * 55)
    print("STEP 6 — Saving All Outputs")
    print("=" * 55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Save splits
    train_path = f"{OUTPUT_DIR}/train.csv"
    val_path   = f"{OUTPUT_DIR}/val.csv"
    test_path  = f"{OUTPUT_DIR}/test.csv"
    full_path  = f"{OUTPUT_DIR}/respiratory_prepared.csv"

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path,     index=False)
    df_test.to_csv(test_path,   index=False)
    df_full.to_csv(full_path,   index=False)

    print(f"\n  ✓ Training set saved:   {train_path}")
    print(f"  ✓ Validation set saved: {val_path}")
    print(f"  ✓ Test set saved:       {test_path}")
    print(f"  ✓ Full dataset saved:   {full_path}")

    # Save CPT as JSON (used by the AI engine)
    cpt_path = f"{OUTPUT_DIR}/cpt.json"
    cpt_data = {
        "diseases": DISEASES,
        "symptoms": SYMPTOM_COLS,
        "cpt": cpt,
        "priors": priors,
        "description": "Conditional Probability Table learned from training data"
    }
    with open(cpt_path, "w") as f:
        json.dump(cpt_data, f, indent=2)
    print(f"  ✓ CPT (AI model data) saved: {cpt_path}")

    # Save feature list
    feat_path = f"{OUTPUT_DIR}/feature_info.json"
    with open(feat_path, "w") as f:
        json.dump({
            "base_symptoms": SYMPTOM_COLS,
            "engineered_features": [
                "symptom_count", "severity_score",
                "has_fever_and_cough", "upper_respiratory",
                "lower_respiratory", "covid_signature"
            ],
            "diseases": DISEASES,
            "total_base_features": len(SYMPTOM_COLS)
        }, f, indent=2)
    print(f"  ✓ Feature info saved:        {feat_path}")


# ================================================================
# STEP 7 — FINAL SUMMARY REPORT
# ================================================================
def final_report(df_train, df_val, df_test, cpt, priors):
    """Print a final summary of everything prepared"""
    print("\n" + "=" * 55)
    print("PHASE 4 COMPLETE — FINAL SUMMARY")
    print("=" * 55)

    print(f"""
  📊 Dataset Splits:
     Training   : {len(df_train)} rows
     Validation : {len(df_val)} rows
     Test       : {len(df_test)} rows
     Total      : {len(df_train)+len(df_val)+len(df_test)} rows

  🧠 AI Model Data (CPT):
     Diseases modeled : {len(DISEASES)}
     Symptoms tracked : {len(SYMPTOM_COLS)}
     CPT entries      : {len(DISEASES) * len(SYMPTOM_COLS)}

  📁 Files saved to: dataset/cleaned_data/
     ✓ train.csv
     ✓ val.csv
     ✓ test.csv
     ✓ respiratory_prepared.csv
     ✓ cpt.json             ← AI engine will use this!
     ✓ feature_info.json

  ✅ Data is 100% ready for the Bayesian AI model.
  Next: Phase 5 — PostgreSQL Database Setup
    """)


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("=" * 55)
    print("RespiraSense AI — Phase 4: Data Preparation")
    print("=" * 55)

    # Load
    df = load_and_validate(CLEANED_PATH)

    # Feature engineering
    df = feature_engineering(df)

    # Balance check
    df = check_and_report_balance(df)

    # Split
    df_train, df_val, df_test = split_dataset(df)

    # Compute CPT from training data
    cpt, priors = compute_cpt_from_data(df_train)

    # Save everything
    save_all(df_train, df_val, df_test, df, cpt, priors)

    # Final report
    final_report(df_train, df_val, df_test, cpt, priors)
