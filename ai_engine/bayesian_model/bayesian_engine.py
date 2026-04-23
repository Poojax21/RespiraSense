# ============================================================
# ai_engine/bayesian_model/bayesian_engine.py
# ============================================================
# UPGRADED: Deep Clinical Diagnosis Engine
# Includes: Personalization, Information Gain, Timeline Tracking
# ============================================================

import numpy as np
from typing import List, Dict, Optional, Tuple
from math import log2

# --- Baseline Metadata (same as before) ---
SYMPTOMS = ["Fever", "Cough", "Shortness of Breath", "Chest Pain", "Wheezing", "Fatigue", "Sore Throat", "Runny Nose", "Loss of Smell", "Persistent Cough"]
DISEASES = ["Pneumonia", "Influenza", "Asthma", "COVID-19", "Bronchitis", "Tuberculosis", "Common Cold"]

# P(Symptom | Disease)
CPT = np.array([
    [0.80, 0.75, 0.85, 0.70, 0.20, 0.70, 0.20, 0.10, 0.05, 0.60],  # Pneumonia
    [0.90, 0.80, 0.40, 0.30, 0.15, 0.85, 0.70, 0.65, 0.20, 0.30],  # Influenza
    [0.15, 0.75, 0.90, 0.30, 0.95, 0.60, 0.10, 0.20, 0.05, 0.70],  # Asthma
    [0.75, 0.65, 0.75, 0.40, 0.15, 0.80, 0.40, 0.30, 0.85, 0.50],  # COVID-19
    [0.40, 0.90, 0.60, 0.45, 0.55, 0.65, 0.30, 0.25, 0.05, 0.85],  # Bronchitis
    [0.70, 0.85, 0.70, 0.55, 0.20, 0.75, 0.15, 0.10, 0.05, 0.90],  # Tuberculosis
    [0.30, 0.70, 0.15, 0.10, 0.10, 0.50, 0.80, 0.85, 0.30, 0.20],  # Common Cold
])

PRIORS = {
    "Pneumonia": 0.08, "Influenza": 0.18, "Asthma": 0.12, "COVID-19": 0.10,
    "Bronchitis": 0.20, "Tuberculosis": 0.04, "Common Cold": 0.28
}

EMERGENCY_SYMPTOMS = ["Shortness of Breath", "Chest Pain"]

class BayesianEngine:
    def __init__(self):
        self.symptoms = SYMPTOMS
        self.diseases = DISEASES
        self.cpt = CPT
        self.base_priors = PRIORS

    def _get_adjusted_priors(self, profile: Dict = None) -> np.ndarray:
        """
        [NEW] Adjusts priors based on Patient Profile (Personalization)
        """
        priors_vec = np.array([self.base_priors[d] for d in self.diseases])
        risk_multipliers = np.ones(len(self.diseases))
        
        if not profile:
            return priors_vec

        # Personalization Logic
        if profile.get('is_smoker'):
            risk_multipliers[4] *= 1.8  # Bronchitis risk ↑
            risk_multipliers[0] *= 1.3  # Pneumonia risk ↑
        
        if profile.get('location_type') == "High Pollution":
            risk_multipliers[2] *= 2.0  # Asthma risk ↑↑
            risk_multipliers[4] *= 1.5  # Bronchitis risk ↑
            
        if profile.get('age', 30) > 65:
            risk_multipliers[0] *= 2.5  # Elderly Pneumonia risk high
            risk_multipliers[1] *= 1.5  # Influenza risk ↑

        if profile.get('season') == "Winter":
            risk_multipliers[1] *= 1.6  # Flu Season
            risk_multipliers[3] *= 1.2  # COVID overlap
        elif profile.get('season') == "Summer":
            risk_multipliers[2] *= 1.5  # Asthma risk ↑ due to heat, humidity, pollen
        elif profile.get('season') == "Monsoon":
            risk_multipliers[6] *= 1.5  # Common Cold ↑

        adjusted = priors_vec * risk_multipliers
        return adjusted / np.sum(adjusted)

    def infer(self, symptoms: List[str], profile: Dict = None, timeline: List[Dict] = None) -> Dict[str, float]:
        """
        [UPGRADED] Inference with Profile and Timeline contexts
        """
        adjusted_priors = self._get_adjusted_priors(profile)
        
        if not symptoms:
            return {d: adjusted_priors[i] for i, d in enumerate(self.diseases)}

        sym_indices = [self.symptoms.index(s) for s in symptoms if s in self.symptoms]
        posteriors = {}

        for i, disease in enumerate(self.diseases):
            likelihood = 1.0
            for j in sym_indices:
                p_s_given_d = self.cpt[i][j]
                
                # [NEW] Timeline Factor: Weight symptoms by onset day
                # Significant onset on Day 1-2 for respiratory viruses
                if timeline:
                    sym_name = self.symptoms[j]
                    entry = next((e for e in timeline if e['symptom'] == sym_name), None)
                    if entry and entry['day'] > 5 and i in [1, 3, 6]: # Late onset for Viral infections is unusual
                        likelihood *= 0.8 # Slight penalty for late onset of typical early symptoms
                
                likelihood *= p_s_given_d

            posteriors[disease] = likelihood * adjusted_priors[i]

        total = sum(posteriors.values())
        return {d: v / total for d, v in posteriors.items()} if total > 0 else {d: adjusted_priors[i] for i, d in enumerate(self.diseases)}

    def calculate_information_gain(self, current_probs: Dict[str, float], excluded_symptoms: List[str]) -> List[Dict]:
        """
        [NEW] Adaptive Questioning Logic using Shannon Entropy
        """
        probs_vec = np.array([current_probs[d] for d in self.diseases])
        
        def entropy(p):
            return -np.sum(p * np.log2(p + 1e-12))
        
        current_entropy = entropy(probs_vec)
        results = []
        
        for j, sym in enumerate(self.symptoms):
            if sym in excluded_symptoms: continue
            
            # P(S=True) = sum_d P(S|D) * P(D)
            ps_true = np.sum(self.cpt[:, j] * probs_vec)
            ps_false = 1 - ps_true
            
            if ps_true < 0.01 or ps_false < 0.01: continue
            
            # P(D | S=True)
            pd_given_s_true = (self.cpt[:, j] * probs_vec) / ps_true
            # P(D | S=False)
            pd_given_s_false = ((1 - self.cpt[:, j]) * probs_vec) / ps_false
            
            ig = current_entropy - (ps_true * entropy(pd_given_s_true) + ps_false * entropy(pd_given_s_false))
            results.append({"symptom": sym, "information_gain": float(ig)})
            
        return sorted(results, key=lambda x: x['information_gain'], reverse=True)[:3]

    def check_emergency(self, symptoms: List[str], sensors: Dict = None) -> Dict:
        """
        [NEW] Emergency Detection Logic
        """
        alert = {"is_emergency": False, "severity": "Normal", "message": "Standard care recommended."}
        
        # Red Flag Symptoms
        flags = [s for s in symptoms if s in EMERGENCY_SYMPTOMS]
        if flags:
            alert = {"is_emergency": True, "severity": "Warning", "message": f"Critical symptoms detected: {', '.join(flags)}. Consult a doctor immediately."}
            
        # Sensor Thresholds
        if sensors:
            spo2 = sensors.get('spo2')
            if spo2 and spo2 < 92:
                alert = {"is_emergency": True, "severity": "Critical", "message": f"Oxygen Saturation (SpO2) is dangerously low ({spo2}%). Immediate emergency care is required!"}
            elif spo2 and spo2 < 94:
                alert = {"is_emergency": True, "severity": "Warning", "message": f"Oxygen Saturation is low ({spo2}%). Monitor closely."}
                
        return alert

    def get_differential_comparison(self, disease_a: str, disease_b: str) -> List[Dict]:
        """
        [NEW] Data for the UI Comparison Table
        """
        idx_a = self.diseases.index(disease_a)
        idx_b = self.diseases.index(disease_b)
        
        features = [
            ("Fever", 0), ("Shortness of Breath", 2), ("Loss of Smell", 8), ("Persistent Cough", 9)
        ]
        comparison = []
        for feat, idx in features:
            pa = self.cpt[idx_a][idx]
            pb = self.cpt[idx_b][idx]
            comparison.append({
                "feature": feat,
                "disease_a_val": "Common" if pa > 0.7 else "Moderate" if pa > 0.4 else "Rare",
                "disease_b_val": "Common" if pb > 0.7 else "Moderate" if pb > 0.4 else "Rare"
            })
        return comparison

    def rank_diseases(self, symptoms: List[str]) -> List[Dict]:
        """Ranked list of diseases by probability (used by viz routes)."""
        probs = self.infer(symptoms)
        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return [{"disease": d, "probability": round(p, 4), "percentage": f"{p*100:.1f}%"} for d, p in ranked]

    def get_cpt_matrix(self) -> Dict:
        """Returns CPT as dict for visualization."""
        return {"diseases": self.diseases, "symptoms": self.symptoms, "matrix": self.cpt.tolist()}

bayesian_engine = BayesianEngine()
