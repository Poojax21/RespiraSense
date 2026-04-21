"""
================================================================
database/mongo_queries.py — MongoDB Query Helper Functions
================================================================
Reusable functions for all database operations.
These are called by the FastAPI backend routes.
================================================================
"""

import json
from typing import List, Dict, Optional
from datetime import datetime
from pymongo.database import Database
from bson import ObjectId


def _serialize(doc) -> Dict:
    """Convert MongoDB document to JSON-safe dict (handles ObjectId)"""
    if doc and "_id" in doc:
        doc["_id"] = str(doc["_id"])
    return doc


# ================================================================
# PREDICTION OPERATIONS
# ================================================================

def save_prediction(
    db: Database,
    user_id: Optional[str],
    symptoms: List[str],
    top_disease: str,
    probability: float,
    all_results: List[Dict],
    explanation: Dict
) -> str:
    """Save a prediction and return its ID"""
    doc = {
        "user_id":      user_id,
        "symptoms_used":symptoms,
        "top_disease":  top_disease,
        "probability":  probability,
        "all_results":  all_results,
        "explanation":  explanation,
        "created_at":   datetime.utcnow()
    }
    result = db.predictions.insert_one(doc)
    return str(result.inserted_id)


def get_prediction_history(db: Database, limit: int = 10) -> List[Dict]:
    """Get the most recent predictions"""
    cursor = db.predictions.find(
        {},
        {"_id": 1, "symptoms_used": 1, "top_disease": 1,
         "probability": 1, "created_at": 1}
    ).sort("created_at", -1).limit(limit)

    return [_serialize(doc) for doc in cursor]


def get_total_predictions(db: Database) -> int:
    """Total number of predictions made"""
    return db.predictions.count_documents({})


# ================================================================
# CPT OPERATIONS
# ================================================================

def load_cpt_from_db(db: Database) -> Dict:
    """
    Load CPT as nested dict: {disease: {symptom: probability}}
    """
    cpt = {}
    for doc in db.cpt_values.find({}, {"_id": 0}):
        disease = doc["disease_name"]
        symptom = doc["symptom_name"]
        prob    = doc["probability"]
        if disease not in cpt:
            cpt[disease] = {}
        cpt[disease][symptom] = prob
    return cpt


def get_disease_priors(db: Database) -> Dict[str, float]:
    """Load prior probabilities P(Disease)"""
    priors = {}
    for doc in db.diseases.find({}, {"_id": 0, "disease_name": 1, "prior_prob": 1}):
        priors[doc["disease_name"]] = doc["prior_prob"]
    return priors


# ================================================================
# SYMPTOM & DISEASE OPERATIONS
# ================================================================

def get_all_symptoms(db: Database) -> List[Dict]:
    """Get all symptoms"""
    return [_serialize(doc) for doc in
            db.symptoms.find({}).sort("symptom_name", 1)]


def get_all_diseases(db: Database) -> List[Dict]:
    """Get all diseases"""
    return [_serialize(doc) for doc in
            db.diseases.find({}).sort("disease_name", 1)]


# ================================================================
# USER OPERATIONS
# ================================================================

def get_user_by_email(db: Database, email: str) -> Optional[Dict]:
    """Find a user by email"""
    doc = db.users.find_one({"email": email})
    return _serialize(doc) if doc else None


def create_user(db: Database, name: str, email: str, hashed_password: str) -> str:
    """Create a new user and return their ID"""
    doc = {
        "name":       name,
        "email":      email,
        "password":   hashed_password,
        "role":       "user",
        "created_at": datetime.utcnow()
    }
    result = db.users.insert_one(doc)
    return str(result.inserted_id)


# ================================================================
# DASHBOARD STATS
# ================================================================

def get_dashboard_stats(db: Database) -> Dict:
    """Get summary statistics"""
    total_preds   = db.predictions.count_documents({})
    total_users   = db.users.count_documents({})
    total_symptoms= db.symptoms.count_documents({})
    total_diseases= db.diseases.count_documents({})

    # Most predicted disease
    pipeline = [
        {"$group": {"_id": "$top_disease", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 1}
    ]
    top = list(db.predictions.aggregate(pipeline))
    most_common = top[0]["_id"] if top else "N/A"

    return {
        "total_predictions": total_preds,
        "total_users":       total_users,
        "total_symptoms":    total_symptoms,
        "total_diseases":    total_diseases,
        "most_predicted":    most_common,
    }
