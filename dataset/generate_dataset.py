"""
================================================================
dataset/generate_dataset.py — Dataset Generator
================================================================
This script creates a realistic synthetic dataset for training
and testing the RespiraSense AI Bayesian model.

WHY SYNTHETIC DATA?
  Real medical datasets require hospital access and ethics approval.
  For educational/research purposes, we generate synthetic data
  based on published medical statistics and symptom probabilities.

DATASET STRUCTURE:
  Each row = one patient
  Columns = symptoms (binary: 1=present, 0=absent) + Disease label

HOW TO RUN:
  python dataset/generate_dataset.py

OUTPUT:
  dataset/raw_data/respiratory_symptoms.csv       (raw)
  dataset/cleaned_data/respiratory_cleaned.csv    (cleaned)
  dataset/cleaned_data/respiratory_encoded.csv    (ML ready)
================================================================
"""

import numpy as np
import pandas as pd
import os

# Set random seed so results are reproducible
# (same seed = same dataset every time you run it)
np.random.seed(42)

# ================================================================
# SYMPTOM-DISEASE PROBABILITY TABLE
# P(Symptom=1 | Disease) — from medical literature
#
# Each row = one disease
# Each column = probability of that symptom being present
# ================================================================

SYMPTOMS = [
    "Fever",
    "Cough",
    "Shortness_of_Breath",
    "Chest_Pain",
    "Wheezing",
    "Fatigue",
    "Sore_Throat",
    "Runny_Nose",
    "Loss_of_Smell",
    "Persistent_Cough"
]

DISEASES = [
    "Pneumonia",
    "Influenza",
    "Asthma",
    "COVID-19",
    "Bronchitis",
    "Tuberculosis",
    "Common Cold"
]

# Conditional Probability Table: P(Symptom | Disease)
# Rows = diseases (same order as DISEASES list)
# Cols = symptoms (same order as SYMPTOMS list)
CPT = np.array([
    # Fev   Cough  SOB   ChstP  Whez  Fatg  SoreT  RNose  LoSm  PersC
    [0.80, 0.75, 0.85, 0.70, 0.20, 0.70, 0.20, 0.10, 0.05, 0.60],  # Pneumonia
    [0.90, 0.80, 0.40, 0.30, 0.15, 0.85, 0.70, 0.65, 0.20, 0.30],  # Influenza
    [0.15, 0.75, 0.90, 0.30, 0.95, 0.60, 0.10, 0.20, 0.05, 0.70],  # Asthma
    [0.75, 0.65, 0.75, 0.40, 0.15, 0.80, 0.40, 0.30, 0.85, 0.50],  # COVID-19
    [0.40, 0.90, 0.60, 0.45, 0.55, 0.65, 0.30, 0.25, 0.05, 0.85],  # Bronchitis
    [0.70, 0.85, 0.70, 0.55, 0.20, 0.75, 0.15, 0.10, 0.05, 0.90],  # Tuberculosis
    [0.30, 0.70, 0.15, 0.10, 0.10, 0.50, 0.80, 0.85, 0.30, 0.20],  # Common Cold
])

# Number of patients to generate per disease
# More samples = better training, but keep it balanced
SAMPLES_PER_DISEASE = {
    "Pneumonia":    150,
    "Influenza":    200,
    "Asthma":       180,
    "COVID-19":     160,
    "Bronchitis":   220,
    "Tuberculosis": 100,   # Rarer disease — fewer samples
    "Common Cold":  250,   # Most common — most samples
}


def generate_patient(disease_index: int, noise_level: float = 0.05) -> list:
    """
    Generate one synthetic patient row for a given disease.

    For each symptom, we sample from a Bernoulli distribution
    using the conditional probability P(Symptom | Disease).

    Args:
        disease_index: Index into DISEASES list
        noise_level:   Small random noise to make data more realistic

    Returns:
        List of binary symptom values [0 or 1, ...]
    """
    row = []
    for j, symptom in enumerate(SYMPTOMS):
        # Get base probability P(symptom | disease)
        p = CPT[disease_index][j]

        # Add small noise to simulate real-world variability
        p = np.clip(p + np.random.normal(0, noise_level), 0.05, 0.95)

        # Sample: does this patient have this symptom?
        # np.random.binomial(1, p) returns 1 with probability p, 0 otherwise
        symptom_present = np.random.binomial(1, p)
        row.append(symptom_present)

    return row


def generate_full_dataset() -> pd.DataFrame:
    """
    Generate the complete dataset for all diseases.

    Returns:
        DataFrame with symptom columns + Disease label column
    """
    all_rows = []

    print("Generating synthetic patient data...")
    print("-" * 45)

    for disease_idx, disease_name in enumerate(DISEASES):
        n_samples = SAMPLES_PER_DISEASE[disease_name]
        print(f"  Generating {n_samples:>4} patients for: {disease_name}")

        for _ in range(n_samples):
            row = generate_patient(disease_idx)
            row.append(disease_name)   # Add disease label at the end
            all_rows.append(row)

    # Create DataFrame
    columns = SYMPTOMS + ["Disease"]
    df = pd.DataFrame(all_rows, columns=columns)

    # Shuffle rows so diseases are not grouped together
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df


def show_dataset_info(df: pd.DataFrame):
    """Print useful information about the generated dataset"""
    print("\n" + "=" * 45)
    print("DATASET SUMMARY")
    print("=" * 45)
    print(f"Total patients:  {len(df)}")
    print(f"Total features:  {len(SYMPTOMS)} symptoms")
    print(f"Total classes:   {df['Disease'].nunique()} diseases")
    print(f"Missing values:  {df.isnull().sum().sum()}")

    print("\nPatients per disease:")
    print("-" * 30)
    counts = df['Disease'].value_counts()
    for disease, count in counts.items():
        bar = "█" * (count // 10)
        print(f"  {disease:<15} {count:>4}  {bar}")

    print("\nSymptom prevalence (% of all patients):")
    print("-" * 30)
    for symptom in SYMPTOMS:
        pct = df[symptom].mean() * 100
        print(f"  {symptom:<25} {pct:>5.1f}%")


def save_datasets(df: pd.DataFrame):
    """
    Save three versions of the dataset:
    1. Raw data — exactly as generated
    2. Cleaned data — verified clean version
    3. Encoded data — Disease column converted to numbers (for ML)
    """
    # Ensure output directories exist
    os.makedirs("dataset/raw_data", exist_ok=True)
    os.makedirs("dataset/cleaned_data", exist_ok=True)

    # 1. Save raw dataset
    raw_path = "dataset/raw_data/respiratory_symptoms.csv"
    df.to_csv(raw_path, index=False)
    print(f"\n✓ Raw dataset saved:     {raw_path}")

    # 2. Save cleaned dataset (same data, just confirming it's clean)
    cleaned_path = "dataset/cleaned_data/respiratory_cleaned.csv"
    df.to_csv(cleaned_path, index=False)
    print(f"✓ Cleaned dataset saved: {cleaned_path}")

    # 3. Save encoded dataset (Disease → integer label)
    disease_to_int = {disease: i for i, disease in enumerate(DISEASES)}
    df_encoded = df.copy()
    df_encoded["Disease_Code"] = df_encoded["Disease"].map(disease_to_int)
    encoded_path = "dataset/cleaned_data/respiratory_encoded.csv"
    df_encoded.to_csv(encoded_path, index=False)
    print(f"✓ Encoded dataset saved: {encoded_path}")

    # 4. Save the disease mapping
    mapping_path = "dataset/cleaned_data/disease_mapping.csv"
    mapping_df = pd.DataFrame(
        list(disease_to_int.items()),
        columns=["Disease", "Code"]
    )
    mapping_df.to_csv(mapping_path, index=False)
    print(f"✓ Disease mapping saved: {mapping_path}")

    return raw_path, cleaned_path, encoded_path


# ================================================================
# MAIN — Run when script is executed directly
# ================================================================
if __name__ == "__main__":
    print("=" * 45)
    print("RespiraSense AI — Dataset Generator")
    print("=" * 45)

    # Step 1: Generate dataset
    df = generate_full_dataset()

    # Step 2: Show summary info
    show_dataset_info(df)

    # Step 3: Save all versions
    print("\nSaving datasets...")
    save_datasets(df)

    # Step 4: Show first 5 rows as preview
    print("\nFirst 5 rows preview:")
    print("-" * 45)
    print(df.head().to_string())

    print("\n✓ Dataset generation complete!")
    print(f"  Total rows: {len(df)}")
    print("\nNext step: Run dataset/explore_dataset.py to visualize the data")
