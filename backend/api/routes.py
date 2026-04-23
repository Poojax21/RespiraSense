from fastapi import APIRouter, HTTPException, UploadFile, File
import shutil
import uuid
import os
import json
from typing import List
from datetime import datetime

# Import our schemas (data shapes)
from backend.models.schemas import (
    DiagnosisRequest, DiagnosisResponse, DiseaseResult,
    SymptomInfluence, SymptomSimulation, TriggeredRule, RiskAssessment,
    EmergencyAlert, DifferentialComparison,
    CounterfactualRequest, CounterfactualResponse,
    NetworkResponse, NetworkNode, NetworkEdge,
    NextQuestionRequest, NextQuestionResponse, QuestionSuggestion,
    ChatRequest, ChatResponse
)
import httpx

# Import our AI engines
from ai_engine.bayesian_model.bayesian_engine import bayesian_engine, SYMPTOMS, DISEASES, CPT, PRIORS
from ai_engine.logic_engine.rule_engine import rule_engine
from ai_engine.explainability.xai_module import xai_module
from database.mongo_operations import save_diagnosis

router = APIRouter()

# ============================================================
# POST /predict — Main Diagnosis Endpoint (CLINICAL OVERHAUL)
# ============================================================
@router.post("/predict", response_model=DiagnosisResponse)
async def predict(request: DiagnosisRequest):
    """
    Main prediction endpoint upgraded for Clinical workflow.
    Accepts symptoms, timeline, patient profile, and sensor data.
    """
    try:
        symptoms = request.symptoms
        profile = request.profile.dict() if request.profile else None
        timeline = [t.dict() for t in request.timeline] if request.timeline else None
        sensors = request.sensors.dict() if request.sensors else None

        # Validate symptoms
        unknown = [s for s in symptoms if s not in SYMPTOMS]
        if unknown:
            raise HTTPException(status_code=400, detail=f"Unknown symptoms: {unknown}")

        # ── Step 1: Bayesian Inference with Context ──────────────────
        # This now handles personalization (age, smoking, location) and timeline weighting
        probabilities = bayesian_engine.infer(symptoms, profile=profile, timeline=timeline)
        
        # ── Step 2: Emergency Detection ──────────────────────────────
        emergency_info = bayesian_engine.check_emergency(symptoms, sensors=sensors)
        emergency = EmergencyAlert(**emergency_info)

        # ── Step 3: Logic Rules & XAI ───────────────────────────────
        ranked = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
        top_disease = ranked[0][0]
        top_prob = ranked[0][1]
        
        triggered = rule_engine.evaluate(symptoms)
        influences_raw = xai_module.symptom_influence(symptoms, top_disease)
        
        # ── Step 4: Confidence & Uncertainty ────────────────────────
        # Confidence is high if one disease stands out clearly
        confidence_score = top_prob
        uncertainty_flag = (top_prob - ranked[1][1]) < 0.15 if len(ranked) > 1 else False

        # ── Step 5: Differential Comparison ─────────────────────────
        differential = None
        if len(ranked) > 1:
            differential_raw = bayesian_engine.get_differential_comparison(top_disease, ranked[1][0])
            differential = [DifferentialComparison(**d) for d in differential_raw]

        # ── Step 6: Risk Analysis (Explanation of Personalization) ─────
        risk_analysis = []
        if profile:
            # We manually re-verify the flags for explanation purposes
            if profile.get('is_smoker'):
                risk_analysis.append(RiskAssessment(feature="Smoking History", multiplier=1.8, reason="Significantly increases baseline risk for Bronchitis and Pneumonia."))
            if profile.get('location_type') == "High Pollution":
                risk_analysis.append(RiskAssessment(feature="Location (Pollution)", multiplier=2.0, reason="High environmental stress increases Asthma and Bronchitis priors."))
            if profile.get('age', 30) > 65:
                risk_analysis.append(RiskAssessment(feature="Age Group (Elderly)", multiplier=2.5, reason="Standard clinical protocol: higher prior for Pneumonia complications."))

        # ── Step 7: Formatting Response ──────────────────────────────
        all_results = [DiseaseResult(disease=d, probability=p, percentage=f"{p*100:.1f}%") for d, p in ranked]
        triggered_rules = [TriggeredRule(**r) for r in triggered[:5]]
        influences = [SymptomInfluence(**inf) for inf in influences_raw]
        simulations = [SymptomSimulation(**sim) for sim in xai_module.comprehensive_simulation(symptoms, top_disease)]

        response = DiagnosisResponse(
            top_disease=top_disease,
            top_probability=top_prob,
            confidence_score=confidence_score,
            uncertainty_flag=uncertainty_flag,
            all_results=all_results,
            triggered_rules=triggered_rules,
            influences=influences,
            simulations=simulations,
            risk_analysis=risk_analysis,
            emergency=emergency,
            differential=differential,
            symptoms_used=symptoms
        )

        if request.user_id:
            save_diagnosis(str(request.user_id), json.loads(response.json()))

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# ============================================================
# POST /clinical/next-question — Adaptive Interviewing
# ============================================================
@router.post("/clinical/next-question", response_model=NextQuestionResponse)
async def next_question(request: NextQuestionRequest):
    """
    Suggests the most discriminative symptoms to ask next.
    Based on Information Gain (Shannon Entropy reduction).
    """
    symptoms = request.symptoms
    profile = request.profile.dict() if request.profile else None
    
    # Get current probabilities to determine current entropy
    current_probs = bayesian_engine.infer(symptoms, profile=profile)
    
    # Calculate best next questions
    suggestions_raw = bayesian_engine.calculate_information_gain(current_probs, excluded_symptoms=symptoms)
    
    suggestions = []
    for s in suggestions_raw:
        suggestions.append(QuestionSuggestion(
            symptom=s['symptom'],
            information_gain=s['information_gain'],
            reason=f"This symptom has high discriminative power to help rule out {max(current_probs, key=current_probs.get)}."
        ))
        
    return NextQuestionResponse(suggestions=suggestions)

# ============================================================
# POST /counterfactual — What-If Analysis
# ============================================================
@router.post("/counterfactual", response_model=CounterfactualResponse)
async def counterfactual(request: CounterfactualRequest):
    """
    Explains the necessity of a specific symptom.
    """
    result = xai_module.counterfactual(
        symptoms=request.symptoms,
        remove_symptom=request.remove_symptom,
        target_disease=request.target_disease
    )
    return CounterfactualResponse(**result)

# ============================================================
# GET /network — Retained for Visualization
# ============================================================
@router.get("/network", response_model=NetworkResponse)
async def get_network():
    nodes = []
    edges = []
    for disease in DISEASES:
        nodes.append(NetworkNode(id=f"disease_{disease.replace(' ', '_')}", label=disease, type="disease", probability=PRIORS[disease]))
    for symptom in SYMPTOMS:
        nodes.append(NetworkNode(id=f"symptom_{symptom.replace(' ', '_')}", label=symptom, type="symptom"))
    for i, disease in enumerate(DISEASES):
        for j, symptom in enumerate(SYMPTOMS):
            weight = float(CPT[i][j])
            if weight > 0.3:
                edges.append(NetworkEdge(source=f"disease_{disease.replace(' ', '_')}", target=f"symptom_{symptom.replace(' ', '_')}", weight=weight))
    return NetworkResponse(nodes=nodes, edges=edges)

@router.get("/health")
async def health():
    return {
        "status": "healthy",
        "ai_engine": "operational",
        "features": ["Personalized Priors", "Timeline Tracking", "Adaptive Interviewing", "Emergency Detection"],
        "diseases_modeled": len(DISEASES),
        "symptoms_supported": len(SYMPTOMS)
    }

@router.get("/symptoms")
async def get_symptoms():
    return {"symptoms": SYMPTOMS}

# ============================================================
# POST /clinical/chat — LLM Chatbot Module
# ============================================================
@router.post("/clinical/chat", response_model=ChatResponse)
async def clinical_chat(request: ChatRequest):
    """
    LLM-powered adaptive interview chatbot using OpenRouter API.
    """
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENROUTER_API_KEY not configured.")

    profile_text = "Unknown"
    if request.profile:
        p = request.profile
        profile_text = f"Age: {p.age}, Gender: {p.gender}, Smoker: {p.is_smoker}, Location: {p.location_type}, Season: {p.season}"
    
    symptoms_text = ", ".join(request.symptoms) if request.symptoms else "None selected"

    system_prompt = (
        "You are an empathetic, highly skilled clinical AI assistant for RespiraSense AI, specializing in respiratory diseases.\n"
        f"The patient has the following profile: {profile_text}\n"
        f"They have currently selected the following symptoms: {symptoms_text}\n\n"
        "Your task is to ask the patient ONE highly discriminative follow-up question to narrow down their possible respiratory condition. "
        "Do not diagnose the patient directly. Keep your response brief, conversational, and focused on gathering exactly one piece of new, useful symptom information."
    )

    messages = [{"role": "system", "content": system_prompt}]
    for msg in request.messages:
        messages.append({"role": msg.role, "content": msg.content})

    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": os.environ.get("FRONTEND_URL", "http://localhost:3000"),
                    "X-Title": "RespiraSense AI Chatbot"
                },
                json={
                    "model": "google/gemini-2.5-flash",
                    "messages": messages,
                    "max_tokens": 150,
                    "temperature": 0.5
                },
                timeout=15.0
            )
            resp.raise_for_status()
            data = resp.json()
            reply = data["choices"][0]["message"]["content"]
            return ChatResponse(reply=reply)
    except Exception as e:
        print(f"Chat API Error: {e}")
        raise HTTPException(status_code=500, detail="Failed to reach AI language model.")

