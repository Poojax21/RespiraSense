"""
================================================================
database/setup_mongodb.py — Phase 5: MongoDB Database Setup
================================================================
This script sets up the complete MongoDB database.

What it does:
  1. Tests connection to local MongoDB
  2. Creates the 'respirasense' database
  3. Creates all collections (like tables)
  4. Creates indexes for fast queries
  5. Seeds symptoms data
  6. Seeds diseases data
  7. Loads CPT values from Phase 4
  8. Creates a test user
  9. Verifies everything

HOW TO RUN:
  python database/setup_mongodb.py

REQUIREMENT:
  MongoDB must be running locally on port 27017
  (It starts automatically after installation on Windows)
================================================================
"""

import json
import os
import sys
from datetime import datetime
from pymongo import MongoClient, ASCENDING
from pymongo.errors import ConnectionFailure, DuplicateKeyError
from dotenv import load_dotenv

load_dotenv()

# ================================================================
# CONFIGURATION
# ================================================================
MONGO_URL = os.getenv("MONGO_URL", "mongodb://localhost:27017")
DB_NAME   = "respirasense"

# ================================================================
# SEED DATA
# ================================================================
SYMPTOMS_DATA = [
    {
        "symptom_name":    "Fever",
        "description":     "Elevated body temperature above 38°C",
        "severity_weight": 1.5,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Cough",
        "description":     "Forceful expulsion of air from the lungs",
        "severity_weight": 1.0,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Shortness of Breath",
        "description":     "Difficulty breathing or feeling breathless",
        "severity_weight": 2.0,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Chest Pain",
        "description":     "Discomfort or pain in the chest area",
        "severity_weight": 2.0,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Wheezing",
        "description":     "High-pitched whistling sound when breathing",
        "severity_weight": 1.5,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Fatigue",
        "description":     "Extreme tiredness or lack of energy",
        "severity_weight": 1.0,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Sore Throat",
        "description":     "Pain or irritation in the throat",
        "severity_weight": 1.0,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Runny Nose",
        "description":     "Excess mucus drainage from nasal passages",
        "severity_weight": 0.8,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Loss of Smell",
        "description":     "Inability to detect odors (anosmia)",
        "severity_weight": 1.3,
        "created_at":      datetime.utcnow()
    },
    {
        "symptom_name":    "Persistent Cough",
        "description":     "Cough lasting more than 3 weeks",
        "severity_weight": 1.8,
        "created_at":      datetime.utcnow()
    },
]

DISEASES_DATA = [
    {
        "disease_name": "Pneumonia",
        "icd_code":     "J18",
        "prior_prob":   0.1231,
        "description":  "Infection that inflames air sacs in one or both lungs",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "Influenza",
        "icd_code":     "J11",
        "prior_prob":   0.1677,
        "description":  "Contagious respiratory illness caused by influenza viruses",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "Asthma",
        "icd_code":     "J45",
        "prior_prob":   0.1062,
        "description":  "Condition causing airways to narrow and swell",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "COVID-19",
        "icd_code":     "U07",
        "prior_prob":   0.1635,
        "description":  "Infectious disease caused by SARS-CoV-2 coronavirus",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "Bronchitis",
        "icd_code":     "J40",
        "prior_prob":   0.2017,
        "description":  "Inflammation of the lining of bronchial tubes",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "Tuberculosis",
        "icd_code":     "A15",
        "prior_prob":   0.0743,
        "description":  "Serious bacterial infection mainly affecting the lungs",
        "created_at":   datetime.utcnow()
    },
    {
        "disease_name": "Common Cold",
        "icd_code":     "J00",
        "prior_prob":   0.1635,
        "description":  "Viral infection of the upper respiratory tract",
        "created_at":   datetime.utcnow()
    },
]


# ================================================================
# STEP 1 — TEST CONNECTION
# ================================================================
def test_connection(client: MongoClient) -> bool:
    print("\n" + "=" * 55)
    print("STEP 1 — Test MongoDB Connection")
    print("=" * 55)

    try:
        client.admin.command("ping")
        print(f"  ✓ Connected to MongoDB at {MONGO_URL}")
        print(f"  ✓ Server is responding")

        # Show MongoDB version
        info = client.server_info()
        print(f"  ✓ MongoDB version: {info.get('version', 'unknown')}")
        return True

    except ConnectionFailure as e:
        print(f"  ❌ Cannot connect to MongoDB: {e}")
        print("""
  Troubleshooting:
  1. Make sure MongoDB is running
  2. Open Services (Win+R → services.msc)
  3. Find 'MongoDB' → Right click → Start
  4. Or run: net start MongoDB
        """)
        return False


# ================================================================
# STEP 2 — CREATE DATABASE & COLLECTIONS
# ================================================================
def setup_collections(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 2 — Create Collections")
    print("=" * 55)

    # In MongoDB, collections are created automatically
    # when you first insert data — but we can pre-create
    # them with validation rules for data integrity

    collections_to_create = {
        "users":       "Stores user accounts",
        "symptoms":    "Master list of all symptoms",
        "diseases":    "Master list of all diseases",
        "predictions": "All diagnosis predictions made",
        "cpt_values":  "Conditional Probability Table for Bayesian AI",
    }

    existing = db.list_collection_names()

    for name, purpose in collections_to_create.items():
        if name not in existing:
            db.create_collection(name)
            print(f"  ✓ Created collection: '{name}' — {purpose}")
        else:
            print(f"  → Already exists:   '{name}'")


# ================================================================
# STEP 3 — CREATE INDEXES
# ================================================================
def create_indexes(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 3 — Create Indexes for Fast Queries")
    print("=" * 55)

    # Indexes speed up lookups — like an index in a book
    # Without indexes, MongoDB scans every document

    # Users — fast lookup by email
    db.users.create_index(
        [("email", ASCENDING)],
        unique=True,
        name="email_unique"
    )
    print("  ✓ users.email          — unique index")

    # Symptoms — fast lookup by name
    db.symptoms.create_index(
        [("symptom_name", ASCENDING)],
        unique=True,
        name="symptom_name_unique"
    )
    print("  ✓ symptoms.symptom_name — unique index")

    # Diseases — fast lookup by name
    db.diseases.create_index(
        [("disease_name", ASCENDING)],
        unique=True,
        name="disease_name_unique"
    )
    print("  ✓ diseases.disease_name — unique index")

    # Predictions — fast lookup by user and date
    db.predictions.create_index(
        [("user_id", ASCENDING), ("created_at", ASCENDING)],
        name="predictions_user_date"
    )
    print("  ✓ predictions.user_id + created_at — compound index")

    # CPT — fast lookup by disease + symptom
    db.cpt_values.create_index(
        [("disease_name", ASCENDING), ("symptom_name", ASCENDING)],
        unique=True,
        name="cpt_disease_symptom"
    )
    print("  ✓ cpt_values.disease+symptom — unique compound index")

    print("\n  ✓ All indexes created successfully")


# ================================================================
# STEP 4 — SEED SYMPTOMS
# ================================================================
def seed_symptoms(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 4 — Seed Symptoms Data")
    print("=" * 55)

    inserted = 0
    skipped  = 0

    for symptom in SYMPTOMS_DATA:
        # update_one with upsert=True:
        # If document exists → skip, if not → insert
        result = db.symptoms.update_one(
            {"symptom_name": symptom["symptom_name"]},  # find by name
            {"$setOnInsert": symptom},                   # insert if not found
            upsert=True
        )

        if result.upserted_id:
            print(f"  ✓ Inserted: {symptom['symptom_name']}")
            inserted += 1
        else:
            print(f"  → Skipped (exists): {symptom['symptom_name']}")
            skipped += 1

    print(f"\n  Inserted: {inserted} | Skipped: {skipped} | Total: {len(SYMPTOMS_DATA)}")


# ================================================================
# STEP 5 — SEED DISEASES
# ================================================================
def seed_diseases(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 5 — Seed Diseases Data")
    print("=" * 55)

    inserted = 0
    skipped  = 0

    for disease in DISEASES_DATA:
        result = db.diseases.update_one(
            {"disease_name": disease["disease_name"]},
            {"$setOnInsert": disease},
            upsert=True
        )

        if result.upserted_id:
            print(f"  ✓ Inserted: {disease['disease_name']:<15} "
                  f"ICD:{disease['icd_code']}  Prior:{disease['prior_prob']:.4f}")
            inserted += 1
        else:
            print(f"  → Skipped (exists): {disease['disease_name']}")
            skipped += 1

    print(f"\n  Inserted: {inserted} | Skipped: {skipped} | Total: {len(DISEASES_DATA)}")


# ================================================================
# STEP 6 — SEED CPT FROM PHASE 4 DATA
# ================================================================
def seed_cpt(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 6 — Load CPT from Phase 4 (cpt.json)")
    print("=" * 55)

    cpt_path = "dataset/cleaned_data/cpt.json"

    if not os.path.exists(cpt_path):
        print(f"  ⚠️  cpt.json not found at {cpt_path}")
        print("  Run Phase 4 first: python dataset/prepare_dataset.py")
        return

    with open(cpt_path, "r") as f:
        cpt_data = json.load(f)

    inserted = 0
    updated  = 0

    for disease, symptoms in cpt_data["cpt"].items():
        for symptom, probability in symptoms.items():
            result = db.cpt_values.update_one(
                # Find by disease + symptom combination
                {
                    "disease_name": disease,
                    "symptom_name": symptom
                },
                # Set or update the probability value
                {
                    "$set": {
                        "disease_name": disease,
                        "symptom_name": symptom,
                        "probability":  probability,
                        "updated_at":   datetime.utcnow()
                    }
                },
                upsert=True
            )

            if result.upserted_id:
                inserted += 1
            else:
                updated += 1

    total = inserted + updated
    print(f"  ✓ Loaded {total} CPT values into MongoDB")
    print(f"  ✓ ({len(cpt_data['cpt'])} diseases × {len(cpt_data['symptoms'])} symptoms)")
    print(f"  ✓ Inserted: {inserted} | Updated: {updated}")

    # Store priors too
    for disease, prior in cpt_data["priors"].items():
        db.diseases.update_one(
            {"disease_name": disease},
            {"$set": {"prior_prob": prior}}
        )
    print(f"  ✓ Updated prior probabilities for all {len(cpt_data['priors'])} diseases")


# ================================================================
# STEP 7 — CREATE TEST USER
# ================================================================
def create_test_user(db) -> None:
    print("\n" + "=" * 55)
    print("STEP 7 — Create Test User")
    print("=" * 55)

    test_user = {
        "name":       "Test User",
        "email":      "test@respirasense.ai",
        "password":   "hashed_password_change_in_production",
        "role":       "admin",
        "created_at": datetime.utcnow()
    }

    result = db.users.update_one(
        {"email": test_user["email"]},
        {"$setOnInsert": test_user},
        upsert=True
    )

    if result.upserted_id:
        print("  ✓ Test user created:")
        print("    Email : test@respirasense.ai")
        print("    Role  : admin")
    else:
        print("  → Test user already exists")


# ================================================================
# STEP 8 — VERIFY DATABASE
# ================================================================
def verify_database(db) -> bool:
    print("\n" + "=" * 55)
    print("STEP 8 — Verification")
    print("=" * 55)

    collections = [
        "users", "symptoms", "diseases",
        "predictions", "cpt_values"
    ]

    print(f"\n  {'Collection':<15} {'Documents':>12}")
    print(f"  {'-'*30}")

    all_ok = True
    for col in collections:
        try:
            count = db[col].count_documents({})
            status = "✓"
            print(f"  {status} {col:<13} {count:>12} documents")
        except Exception as e:
            print(f"  ❌ {col:<13} ERROR: {e}")
            all_ok = False

    # Show sample from diseases collection
    print(f"\n  Sample diseases stored in MongoDB:")
    for doc in db.diseases.find({}, {"_id": 0, "disease_name": 1, "icd_code": 1, "prior_prob": 1}):
        print(f"    {doc['disease_name']:<15} ICD:{doc['icd_code']:<6} Prior:{doc['prior_prob']:.4f}")

    # Show sample CPT entry
    print(f"\n  Sample CPT values (P(Symptom | Disease)):")
    sample_cpt = list(db.cpt_values.find(
        {"disease_name": "COVID-19"},
        {"_id": 0, "symptom_name": 1, "probability": 1}
    ).sort("probability", -1).limit(3))

    for entry in sample_cpt:
        print(f"    P({entry['symptom_name']:<20} | COVID-19) = {entry['probability']:.3f}")

    return all_ok


# ================================================================
# UPDATE .env FILE
# ================================================================
def update_env_file() -> None:
    """Create or update .env file with MongoDB settings"""
    env_content = """# ============================================================
# .env — RespiraSense AI Environment Variables
# ============================================================

# MongoDB Connection
MONGO_URL=mongodb://localhost:27017
DB_NAME=respirasense

# App Settings
SECRET_KEY=respirasense-secret-key-2024
APP_NAME=RespiraSense AI
APP_VERSION=1.0.0
DEBUG=True

# Frontend
FRONTEND_URL=http://localhost:3000
"""
    if not os.path.exists(".env"):
        with open(".env", "w") as f:
            f.write(env_content)
        print("  ✓ Created .env file with MongoDB settings")
    else:
        print("  → .env file already exists (not overwritten)")


# ================================================================
# MAIN
# ================================================================
if __name__ == "__main__":
    print("=" * 55)
    print("RespiraSense AI — Phase 5: MongoDB Setup")
    print("=" * 55)

    # Create/update .env
    print("\nSetting up environment...")
    update_env_file()

    # Connect to MongoDB
    print(f"\nConnecting to MongoDB at {MONGO_URL}...")
    client = MongoClient(MONGO_URL, serverSelectionTimeoutMS=5000)

    # Test connection first
    if not test_connection(client):
        print("\n❌ Cannot proceed — MongoDB is not running.")
        print("   Start MongoDB then run this script again.")
        sys.exit(1)

    # Get our database
    db = client[DB_NAME]
    print(f"\n  ✓ Using database: '{DB_NAME}'")

    # Run all setup steps
    setup_collections(db)
    create_indexes(db)
    seed_symptoms(db)
    seed_diseases(db)
    seed_cpt(db)
    create_test_user(db)
    success = verify_database(db)

    client.close()

    # Final result
    print("\n" + "=" * 55)
    if success:
        print("✅ Phase 5 Complete — MongoDB Ready!")
        print("=" * 55)
        print("""
  MongoDB database 'respirasense' is fully set up:
    ✓ 5 collections created
    ✓ Indexes created for fast queries
    ✓ 10 symptoms loaded
    ✓ 7 diseases loaded
    ✓ 70 CPT probability values loaded
    ✓ Test user created

  You can view your data in MongoDB Compass:
    → Open MongoDB Compass
    → Connect to: mongodb://localhost:27017
    → Open database: respirasense

  Next: Phase 6 — Backend API Development
        """)
    else:
        print("⚠️  Setup completed with some errors — check above")
