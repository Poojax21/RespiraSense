import json
import os
from datetime import datetime
import hashlib
import uuid

DB_FILE = os.path.join(os.path.dirname(__file__), "db.json")

def load_db():
    if not os.path.exists(DB_FILE):
        return {"users": [], "patients": [], "doctors": [], "history": []}
    with open(DB_FILE, "r") as f:
        try:
            return json.load(f)
        except:
            return {"users": [], "patients": [], "doctors": [], "history": []}

def save_db(data):
    with open(DB_FILE, "w") as f:
        json.dump(data, f, indent=4)

def hash_password(password: str) -> str:
    # Simple hash for demo
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(user_data: dict) -> dict:
    db = load_db()
    existing = next((u for u in db["users"] if u["email"] == user_data["email"]), None)
    if existing:
        return None
    
    user_data["_id"] = str(uuid.uuid4())
    # Hash password
    user_data["password"] = hash_password(user_data["password"])
    user_data["created_at"] = datetime.utcnow().isoformat()
    
    db["users"].append(user_data)
    
    # Create profile depending on role
    if user_data["role"] == "patient":
        db["patients"].append({"user_id": user_data["_id"], "name": user_data["name"]})
    elif user_data["role"] == "doctor":
        db["doctors"].append({"user_id": user_data["_id"], "name": user_data["name"]})
        
    save_db(db)
    return user_data

def verify_user(email: str, password: str) -> dict:
    db = load_db()
    user = next((u for u in db["users"] if u["email"] == email), None)
    if not user:
        return None
    if user["password"] == hash_password(password):
        return user
    return None

def get_patient_profile(user_id: str) -> dict:
    db = load_db()
    return next((p for p in db["patients"] if p["user_id"] == user_id), None)

def update_patient_profile(user_id: str, profile_data: dict) -> dict:
    db = load_db()
    patient = next((p for p in db["patients"] if p["user_id"] == user_id), None)
    if patient:
        patient.update(profile_data)
        patient["user_id"] = user_id
    else:
        profile_data["user_id"] = user_id
        db["patients"].append(profile_data)
        patient = profile_data
    save_db(db)
    return patient

def get_doctor_profile(user_id: str) -> dict:
    db = load_db()
    return next((d for d in db["doctors"] if d["user_id"] == user_id), None)

def get_all_patients():
    db = load_db()
    return db["patients"]

def save_diagnosis(patient_id: str, diagnosis_data: dict):
    db = load_db()
    patient = next((p for p in db["patients"] if p["user_id"] == patient_id), None)
    record = {
        "_id": str(uuid.uuid4()),
        "patient_id": patient_id,
        "patient_name": patient.get("name", "Unknown") if patient else "Unknown",
        "timestamp": datetime.utcnow().isoformat(),
        "symptoms": diagnosis_data.get("symptoms_used", []),
        "top_disease": diagnosis_data.get("top_disease", ""),
        "confidence_score": diagnosis_data.get("confidence_score", 0.0),
        "risk_analysis": diagnosis_data.get("risk_analysis", []),
        "emergency": diagnosis_data.get("emergency", {}),
        "full_result": diagnosis_data
    }
    db["history"].append(record)
    save_db(db)
    return record

def get_patient_history(patient_id: str = None):
    db = load_db()
    if patient_id:
        h = [r for r in db["history"] if r["patient_id"] == patient_id]
    else:
        h = db["history"]
    h.sort(key=lambda x: x["timestamp"], reverse=True)
    return h
