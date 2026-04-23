from fastapi import APIRouter, HTTPException
from backend.models.schemas import PatientRecord, DoctorProfile, DiagnosisHistoryResponse
from database.mongo_operations import (
    get_patient_profile, update_patient_profile, get_doctor_profile, 
    get_all_patients, get_patient_history
)
from typing import List

router = APIRouter()

@router.get("/patient/{user_id}", response_model=PatientRecord)
async def get_patient(user_id: str):
    profile = get_patient_profile(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Patient profile not found")
    profile["user_id"] = user_id
    return PatientRecord(**profile)

@router.put("/patient/{user_id}", response_model=PatientRecord)
async def update_patient(user_id: str, profile_data: PatientRecord):
    updated = update_patient_profile(user_id, profile_data.dict(exclude={"user_id"}))
    updated["user_id"] = user_id
    return PatientRecord(**updated)

@router.get("/doctor/{user_id}", response_model=DoctorProfile)
async def get_doctor(user_id: str):
    profile = get_doctor_profile(user_id)
    if not profile:
        raise HTTPException(status_code=404, detail="Doctor profile not found")
    profile["user_id"] = user_id
    return DoctorProfile(**profile)

@router.get("/history/patient/{user_id}", response_model=List[DiagnosisHistoryResponse])
async def get_history(user_id: str):
    history = get_patient_history(user_id)
    for h in history:
        h["id"] = str(h["_id"])
    return [DiagnosisHistoryResponse(**h) for h in history]

@router.get("/patients", response_model=List[PatientRecord])
async def get_patients():
    patients = get_all_patients()
    for p in patients:
        p["user_id"] = str(p.get("user_id", p.get("_id")))
    return [PatientRecord(**p) for p in patients]

@router.get("/history", response_model=List[DiagnosisHistoryResponse])
async def get_all_history():
    history = get_patient_history()
    for h in history:
        h["id"] = str(h["_id"])
    return [DiagnosisHistoryResponse(**h) for h in history]
