# ============================================================
# backend/models/schemas.py — Pydantic Request/Response Schemas
# ============================================================
# These schemas define the SHAPE of data going in and out
# of our API endpoints.
# ============================================================

from pydantic import BaseModel, EmailStr, Field
from typing import List, Optional, Dict
from datetime import datetime


# ============================================================
# AUTH SCHEMAS
# ============================================================

class UserCreate(BaseModel):
    """Data required to register a new user"""
    name: str
    email: EmailStr
    password: str

class UserLogin(BaseModel):
    """Data required to log in"""
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    """Returned user data"""
    user_id: int
    name: str
    email: str
    role: str

    class Config:
        from_attributes = True


# ============================================================
# CLINICAL DATA SCHEMAS
# ============================================================

class PatientProfile(BaseModel):
    """Personalized profile data for prior risk adjustment"""
    age: int
    gender: str          # "Male", "Female", "Other"
    is_smoker: bool = False
    location_type: str = "Urban" # "Urban", "Rural", "High Pollution"
    season: str = "Normal"        # "Normal", "Winter/Flu Season", "Monsoon"

class SymptomEntry(BaseModel):
    """A symptom with its onset timeline"""
    symptom: str
    day: int = 1         # Day 1, Day 3, etc.

class SensorData(BaseModel):
    """Input from wearables or manual thermometers"""
    spo2: Optional[float] = None        # Oxygen saturation %
    heart_rate: Optional[float] = None  # Beats per minute
    temperature: Optional[float] = None  # Celsius

class RiskAssessment(BaseModel):
    """Explains how profile features affected the diagnosis"""
    feature: str
    multiplier: float
    reason: str


# ============================================================
# DIAGNOSIS SCHEMAS
# ============================================================

class DiseaseResult(BaseModel):
    """One disease with its probability"""
    disease: str
    probability: float
    percentage: str

class SymptomInfluence(BaseModel):
    """Reasoning component: symptom contribution"""
    symptom: str
    impact: float
    impact_pct: str

class SymptomSimulation(BaseModel):
    """What-if simulation result for a symptom"""
    symptom: str
    impact: float
    impact_pct: str
    strength: str
    mode: str      # "present" (impact of removal) or "absent" (impact of addition)
    is_present: bool

class TriggeredRule(BaseModel):
    """Reasoning component: logic rules"""
    conditions: List[str]
    conclusion: str
    confidence: float
    matched: List[str]
    coverage: float

class DifferentialComparison(BaseModel):
    """Compares top diseases across key features"""
    feature: str
    disease_a_val: str
    disease_b_val: str

class EmergencyAlert(BaseModel):
    """Urgency detection status"""
    is_emergency: bool = False
    severity: str = "Normal" # "Normal", "Warning", "Critical"
    message: str = ""

class DiagnosisRequest(BaseModel):
    """
    Main input for POST /predict (Clinical Overhaul)
    """
    symptoms: List[str]
    timeline: Optional[List[SymptomEntry]] = None
    profile: Optional[PatientProfile] = None
    sensors: Optional[SensorData] = None
    user_id: Optional[int] = None

class DiagnosisResponse(BaseModel):
    """
    Comprehensive result from POST /predict
    """
    top_disease: str
    top_probability: float
    confidence_score: float      # 0.0 to 1.0 (Clinical Confidence)
    uncertainty_flag: bool       # True if diseases are too close
    all_results: List[DiseaseResult]
    triggered_rules: List[TriggeredRule]
    influences: List[SymptomInfluence]
    risk_analysis: List[RiskAssessment]
    emergency: EmergencyAlert
    differential: Optional[List[DifferentialComparison]] = None
    simulations: Optional[List[SymptomSimulation]] = None
    symptoms_used: List[str]
    timestamp: datetime = Field(default_factory=datetime.now)


# ============================================================
# ADAPTIVE INTERVIEW SCHAMAS
# ============================================================

class NextQuestionRequest(BaseModel):
    """Input for determining the next best question"""
    symptoms: List[str]
    profile: Optional[PatientProfile] = None

class QuestionSuggestion(BaseModel):
    """A recommended symptom to ask about"""
    symptom: str
    information_gain: float
    reason: str

class NextQuestionResponse(BaseModel):
    """The AI's adaptive questions"""
    suggestions: List[QuestionSuggestion]


# ============================================================
# NETWORK & COUNTERFACTUAL (RETAINED)
# ============================================================

class CounterfactualRequest(BaseModel):
    symptoms: List[str]
    remove_symptom: str
    target_disease: str

class CounterfactualResponse(BaseModel):
    symptom_removed: str
    target_disease: str
    probability_with: float
    probability_without: float
    delta: float
    delta_pct: str
    interpretation: str

class NetworkNode(BaseModel):
    id: str
    label: str
    type: str
    probability: Optional[float] = None

class NetworkEdge(BaseModel):
    source: str
    target: str
    weight: float

class NetworkResponse(BaseModel):
    nodes: List[NetworkNode]
    edges: List[NetworkEdge]
