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
    role: str = "patient" # "patient" or "doctor"

class UserLogin(BaseModel):
    """Data required to log in"""
    email: EmailStr
    password: str

class UserResponse(BaseModel):
    """Returned user data"""
    id: str
    name: str
    email: str
    role: str

    class Config:
        from_attributes = True

class DoctorProfile(BaseModel):
    user_id: str
    specialization: str = ""
    experience_years: int = 0
    hospital: str = ""
    notes: Optional[str] = None

class PatientRecord(BaseModel):
    user_id: str
    name: str = ""
    age: int = Field(default=30, ge=0, le=120)
    gender: str = "Male"
    is_smoker: bool = False
    location_type: str = "Urban"
    season: str = "Normal"
    medical_history: Optional[str] = None

class DiagnosisHistoryResponse(BaseModel):
    id: str
    patient_id: str
    patient_name: str
    timestamp: datetime
    symptoms: List[str]
    top_disease: str
    confidence_score: float
    risk_analysis: List[Dict] = []
    emergency: Dict = {}


# ============================================================
# CLINICAL DATA SCHEMAS
# ============================================================

class PatientProfile(BaseModel):
    """Personalized profile data for prior risk adjustment"""
    age: int = Field(ge=0, le=120)
    gender: str          # "Male", "Female", "Other"
    is_smoker: bool = False
    location_type: str = "Urban" # "Urban", "Rural", "High Pollution"
    season: str = "Normal"        # "Normal", "Winter/Flu Season", "Summer", "Monsoon"

class SymptomEntry(BaseModel):
    """A symptom with its onset timeline"""
    symptom: str
    day: int = 1         # Day 1, Day 3, etc.

class SensorData(BaseModel):
    """Input from wearables or manual thermometers"""
    spo2: Optional[float] = Field(default=None, ge=0, le=100)        # Oxygen saturation %
    heart_rate: Optional[float] = Field(default=None, ge=30, le=300)  # Beats per minute
    temperature: Optional[float] = Field(default=None, ge=30, le=45)  # Celsius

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
    strength: str
    direction: str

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
    rule_id: str
    category: str
    conditions: List[str]
    conclusion: str
    confidence: float
    weight: float
    matched: List[str]
    coverage: float
    match_label: str
    description: str
    severity: str
    excludes: List[str]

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
    user_id: Optional[str] = None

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

# ============================================================
# LLM CHATBOT SCHEMAS
# ============================================================

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    symptoms: List[str]
    profile: Optional[PatientProfile] = None

class ChatResponse(BaseModel):
    reply: str

