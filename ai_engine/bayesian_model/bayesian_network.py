"""
================================================================
ai_engine/bayesian_model/bayesian_network.py — Phase 7
================================================================
This module builds a REAL Bayesian Network using pgmpy.

A Bayesian Network is a Directed Acyclic Graph (DAG) where:
  - Nodes  = random variables (diseases, symptoms)
  - Edges  = conditional dependencies
  - Tables = Conditional Probability Distributions (CPDs)

MATHEMATICAL FOUNDATION:
  The joint probability distribution factorizes as:
  P(D1...Dn, S1...Sm) = ∏ P(Xi | Parents(Xi))

  For diagnosis:
  P(Disease | Symptoms) ∝ P(Symptoms | Disease) × P(Disease)

HOW TO RUN (standalone test):
  python ai_engine/bayesian_model/bayesian_network.py
================================================================
"""

import numpy as np
import json
import os
from typing import List, Dict, Tuple

# Try importing pgmpy — install if missing
try:
    from pgmpy.models import BayesianNetwork
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    PGMPY_AVAILABLE = True
except ImportError:
    PGMPY_AVAILABLE = False
    print("⚠️  pgmpy not installed. Run: pip install pgmpy")
    print("   Falling back to manual Bayesian engine.")


# ================================================================
# NETWORK STRUCTURE
# ================================================================
DISEASES = [
    "Pneumonia", "Influenza", "Asthma", "COVID19",
    "Bronchitis", "Tuberculosis", "CommonCold"
]

# Use underscore names for pgmpy (no spaces/hyphens)
SYMPTOMS = [
    "Fever", "Cough", "Shortness_of_Breath", "Chest_Pain",
    "Wheezing", "Fatigue", "Sore_Throat", "Runny_Nose",
    "Loss_of_Smell", "Persistent_Cough"
]

# Map display names → pgmpy variable names
DISPLAY_TO_VAR = {
    "Fever":               "Fever",
    "Cough":               "Cough",
    "Shortness of Breath": "Shortness_of_Breath",
    "Chest Pain":          "Chest_Pain",
    "Wheezing":            "Wheezing",
    "Fatigue":             "Fatigue",
    "Sore Throat":         "Sore_Throat",
    "Runny Nose":          "Runny_Nose",
    "Loss of Smell":       "Loss_of_Smell",
    "Persistent Cough":    "Persistent_Cough",
    "COVID-19":            "COVID19",
    "Common Cold":         "CommonCold",
}

VAR_TO_DISPLAY = {v: k for k, v in DISPLAY_TO_VAR.items()}

# P(Symptom=1 | Disease) — rows=diseases, cols=symptoms
CPT_MATRIX = np.array([
    # Fev   Cough  SOB   ChstP  Whez  Fatg  SoreT  RNose  LoSm  PersC
    [0.80, 0.75, 0.85, 0.70, 0.20, 0.70, 0.20, 0.10, 0.05, 0.60],  # Pneumonia
    [0.90, 0.80, 0.40, 0.30, 0.15, 0.85, 0.70, 0.65, 0.20, 0.30],  # Influenza
    [0.15, 0.75, 0.90, 0.30, 0.95, 0.60, 0.10, 0.20, 0.05, 0.70],  # Asthma
    [0.75, 0.65, 0.75, 0.40, 0.15, 0.80, 0.40, 0.30, 0.85, 0.50],  # COVID19
    [0.40, 0.90, 0.60, 0.45, 0.55, 0.65, 0.30, 0.25, 0.05, 0.85],  # Bronchitis
    [0.70, 0.85, 0.70, 0.55, 0.20, 0.75, 0.15, 0.10, 0.05, 0.90],  # Tuberculosis
    [0.30, 0.70, 0.15, 0.10, 0.10, 0.50, 0.80, 0.85, 0.30, 0.20],  # CommonCold
])

PRIORS = {
    "Pneumonia":   0.1231,
    "Influenza":   0.1677,
    "Asthma":      0.1062,
    "COVID19":     0.1635,
    "Bronchitis":  0.2017,
    "Tuberculosis":0.0743,
    "CommonCold":  0.1635,
}


class RespiraBayesianNetwork:
    """
    Full Bayesian Network for respiratory disease diagnosis.

    Uses pgmpy library for:
      - Network structure definition
      - CPD specification
      - Variable Elimination inference
    """

    def __init__(self):
        self.model     = None
        self.inference = None
        self.built     = False

        if PGMPY_AVAILABLE:
            self._build_network()
        else:
            print("Using fallback Bayesian engine (pgmpy not available)")

    def _build_network(self):
        """
        Build the Bayesian Network structure and CPDs.

        STRUCTURE:
          Each disease node → each symptom node
          (Disease causes symptoms, not the other way around)

        This creates a Naive Bayes structure which assumes
        symptoms are conditionally independent given the disease.
        """
        print("Building Bayesian Network...")

        # ── Step 1: Define edges (Disease → Symptom) ─────────
        edges = []
        for disease in DISEASES:
            for symptom in SYMPTOMS:
                edges.append((disease, symptom))

        # Create the network model
        self.model = BayesianNetwork(edges)

        # ── Step 2: Define Disease CPDs (prior probs) ─────────
        # Each disease is a root node with just a prior probability
        for i, disease in enumerate(DISEASES):
            prior = PRIORS[disease]
            cpd = TabularCPD(
                variable       = disease,
                variable_card  = 2,          # 2 states: 0=absent, 1=present
                values         = [[1 - prior], [prior]],
                state_names    = {disease: [0, 1]}
            )
            self.model.add_cpds(cpd)

        # ── Step 3: Define Symptom CPDs ───────────────────────
        # Each symptom depends on ALL diseases
        # P(Symptom | Disease_1, Disease_2, ..., Disease_7)
        #
        # For simplicity we use a Noisy-OR model:
        # P(S=0 | all diseases) = ∏ P(S=0 | Di=present)^Di
        for j, symptom in enumerate(SYMPTOMS):
            self._add_symptom_cpd(symptom, j)

        # ── Step 4: Validate the network ─────────────────────
        try:
            assert self.model.check_model()
            print(f"  ✓ Network structure valid")
            print(f"  ✓ {len(DISEASES)} disease nodes")
            print(f"  ✓ {len(SYMPTOMS)} symptom nodes")
            print(f"  ✓ {len(edges)} edges")
        except Exception as e:
            print(f"  ⚠️ Network validation: {e}")

        # ── Step 5: Create inference engine ──────────────────
        try:
            self.inference = VariableElimination(self.model)
            self.built = True
            print(f"  ✓ Variable Elimination inference engine ready")
        except Exception as e:
            print(f"  ⚠️ Inference setup: {e}")
            self.built = False

    def _add_symptom_cpd(self, symptom: str, symptom_idx: int):
        """
        Add a CPD for a symptom node.

        Since each symptom depends on 7 diseases, the full CPD
        table would have 2^7 = 128 combinations.

        We use a simplified approach: treat each disease
        independently and use the max probability across diseases.
        This approximates the Noisy-OR model.
        """
        # Base probability (background noise)
        base_prob = 0.05

        # Get probabilities P(symptom | each disease)
        disease_probs = CPT_MATRIX[:, symptom_idx]

        # For the simplified CPD, we need 2^n_diseases combinations
        # This is too large for full pgmpy with 7 diseases
        # So we use a single-parent approximation per disease
        # and combine via the inference engine

        # Create a marginal CPD using weighted combination
        # P(symptom=1) = base + sum of disease contributions
        n_states = 2**len(DISEASES)

        # Build CPD values using Noisy-OR approximation
        cpd_values_present  = []
        cpd_values_absent   = []

        for combo in range(n_states):
            # Which diseases are active in this combination?
            active_diseases = []
            for d_idx in range(len(DISEASES)):
                if (combo >> d_idx) & 1:
                    active_diseases.append(d_idx)

            if not active_diseases:
                # No disease present — use base rate
                p_symptom = base_prob
            else:
                # Noisy-OR: P(S=0 | diseases) = ∏ (1 - P(S|Di))
                p_not_symptom = 1.0
                for d_idx in active_diseases:
                    p_not_symptom *= (1 - disease_probs[d_idx])
                p_symptom = 1 - p_not_symptom

            p_symptom = np.clip(p_symptom, 0.001, 0.999)
            cpd_values_present.append(p_symptom)
            cpd_values_absent.append(1 - p_symptom)

        cpd = TabularCPD(
            variable       = symptom,
            variable_card  = 2,
            values         = [cpd_values_absent, cpd_values_present],
            evidence       = DISEASES,
            evidence_card  = [2] * len(DISEASES),
            state_names    = {
                symptom: [0, 1],
                **{d: [0, 1] for d in DISEASES}
            }
        )
        self.model.add_cpds(cpd)

    def infer_pgmpy(self, symptoms_present: List[str]) -> Dict[str, float]:
        """
        Run Variable Elimination inference using pgmpy.

        This is the mathematically rigorous approach:
        Query: P(Disease | observed symptoms)
        Method: Variable Elimination algorithm

        Args:
            symptoms_present: List of symptom display names

        Returns:
            Dictionary of {disease_display_name: probability}
        """
        if not self.built or self.inference is None:
            return self.infer_manual(symptoms_present)

        # Convert display names to variable names
        evidence = {}
        for symptom in symptoms_present:
            var_name = DISPLAY_TO_VAR.get(symptom, symptom.replace(" ", "_"))
            if var_name in SYMPTOMS:
                evidence[var_name] = 1  # Symptom is present

        if not evidence:
            return {VAR_TO_DISPLAY.get(d, d): PRIORS[d] for d in DISEASES}

        results = {}
        for disease in DISEASES:
            try:
                query = self.inference.query(
                    variables = [disease],
                    evidence  = evidence,
                    show_progress = False
                )
                # Get P(disease=1 | evidence)
                prob = float(query.values[1])
                display_name = VAR_TO_DISPLAY.get(disease, disease)
                results[display_name] = prob
            except Exception as e:
                # Fallback for this disease
                display_name = VAR_TO_DISPLAY.get(disease, disease)
                results[display_name] = PRIORS[disease]

        # Normalize
        total = sum(results.values())
        if total > 0:
            results = {k: v/total for k, v in results.items()}

        return results

    def infer_manual(self, symptoms_present: List[str]) -> Dict[str, float]:
        """
        Manual Bayesian inference (fallback when pgmpy unavailable).
        Implements Naive Bayes: P(D|S) ∝ P(S|D) × P(D)
        """
        # Map display symptom names to indices
        sym_indices = []
        for s in symptoms_present:
            var = DISPLAY_TO_VAR.get(s, s)
            if var in SYMPTOMS:
                sym_indices.append(SYMPTOMS.index(var))

        scores = {}
        for i, disease in enumerate(DISEASES):
            likelihood = 1.0
            for j in sym_indices:
                likelihood *= CPT_MATRIX[i][j]
            scores[disease] = likelihood * PRIORS[disease]

        total = sum(scores.values())
        display_results = {}
        for disease, score in scores.items():
            display_name = VAR_TO_DISPLAY.get(disease, disease)
            display_results[display_name] = score / total if total > 0 else PRIORS[disease]

        return display_results

    def rank_diseases_pgmpy(self, symptoms: List[str]) -> List[Dict]:
        """
        Main method — infer and rank diseases by probability.
        Uses pgmpy if available, falls back to manual otherwise.
        """
        if self.built:
            probs = self.infer_pgmpy(symptoms)
        else:
            probs = self.infer_manual(symptoms)

        ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
        return [
            {
                "disease":     disease,
                "probability": round(prob, 4),
                "percentage":  f"{prob * 100:.1f}%",
                "method":      "pgmpy" if self.built else "manual"
            }
            for disease, prob in ranked
        ]

    def get_network_structure(self) -> Dict:
        """
        Returns the network structure as a graph dictionary.
        Used by the /network API endpoint for visualization.
        """
        nodes = []
        edges = []

        # Disease nodes
        for disease in DISEASES:
            display = VAR_TO_DISPLAY.get(disease, disease)
            nodes.append({
                "id":          f"disease_{disease}",
                "label":       display,
                "type":        "disease",
                "prior":       PRIORS[disease],
                "prior_pct":   f"{PRIORS[disease]*100:.1f}%"
            })

        # Symptom nodes
        for symptom in SYMPTOMS:
            display = VAR_TO_DISPLAY.get(symptom, symptom.replace("_", " "))
            nodes.append({
                "id":    f"symptom_{symptom}",
                "label": display,
                "type":  "symptom"
            })

        # Edges with weights (only strong connections)
        for i, disease in enumerate(DISEASES):
            for j, symptom in enumerate(SYMPTOMS):
                weight = float(CPT_MATRIX[i][j])
                if weight >= 0.4:
                    edges.append({
                        "source": f"disease_{disease}",
                        "target": f"symptom_{symptom}",
                        "weight": round(weight, 3),
                        "label":  f"{weight:.0%}"
                    })

        return {
            "nodes":         nodes,
            "edges":         edges,
            "total_nodes":   len(nodes),
            "total_edges":   len(edges),
            "diseases":      len(DISEASES),
            "symptoms":      len(SYMPTOMS),
        }

    def get_markov_blanket(self, disease: str) -> Dict:
        """
        Returns the Markov Blanket of a disease node.

        The Markov Blanket of a node is the set of nodes that
        make it conditionally independent of all other nodes.
        For a disease node: its Markov Blanket = its symptoms.
        """
        disease_var = DISPLAY_TO_VAR.get(disease, disease)
        if disease_var not in DISEASES:
            return {"error": f"Unknown disease: {disease}"}

        d_idx = DISEASES.index(disease_var)

        # Find symptoms strongly associated with this disease
        strong_symptoms = []
        for j, symptom in enumerate(SYMPTOMS):
            prob = CPT_MATRIX[d_idx][j]
            display = VAR_TO_DISPLAY.get(symptom, symptom.replace("_", " "))
            strong_symptoms.append({
                "symptom":     display,
                "probability": round(prob, 3),
                "strength":    "strong" if prob > 0.6 else "moderate" if prob > 0.3 else "weak"
            })

        strong_symptoms.sort(key=lambda x: x["probability"], reverse=True)

        return {
            "disease":        disease,
            "markov_blanket": strong_symptoms,
            "top_3_symptoms": [s["symptom"] for s in strong_symptoms[:3]]
        }

    def disease_similarity(self) -> List[Dict]:
        """
        Compute cosine similarity between disease symptom vectors.
        Diseases with similar symptom profiles = high similarity.
        """
        similarities = []

        for i in range(len(DISEASES)):
            for j in range(i + 1, len(DISEASES)):
                vec_i = CPT_MATRIX[i]
                vec_j = CPT_MATRIX[j]

                # Cosine similarity
                dot    = np.dot(vec_i, vec_j)
                norm_i = np.linalg.norm(vec_i)
                norm_j = np.linalg.norm(vec_j)
                sim    = dot / (norm_i * norm_j) if norm_i and norm_j else 0

                d_i = VAR_TO_DISPLAY.get(DISEASES[i], DISEASES[i])
                d_j = VAR_TO_DISPLAY.get(DISEASES[j], DISEASES[j])

                similarities.append({
                    "disease_1":  d_i,
                    "disease_2":  d_j,
                    "similarity": round(float(sim), 4),
                    "similarity_pct": f"{sim*100:.1f}%",
                    "interpretation": (
                        "Very similar symptom profiles" if sim > 0.85 else
                        "Similar symptom profiles"      if sim > 0.70 else
                        "Moderately similar"            if sim > 0.55 else
                        "Different symptom profiles"
                    )
                })

        return sorted(similarities, key=lambda x: x["similarity"], reverse=True)


# ================================================================
# Module-level singleton
# ================================================================
respira_network = RespiraBayesianNetwork()


# ================================================================
# Standalone test
# ================================================================
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("RespiraSense AI — Phase 7: Bayesian Network Test")
    print("=" * 55)

    # Test 1: Basic inference
    symptoms = ["Fever", "Cough", "Loss of Smell"]
    print(f"\nTest 1 — Symptoms: {symptoms}")
    print("-" * 40)
    results = respira_network.rank_diseases_pgmpy(symptoms)
    for r in results:
        bar = "█" * int(r["probability"] * 40)
        print(f"  {r['disease']:<15} {r['percentage']:>7}  {bar}")

    # Test 2: Network structure
    print(f"\nTest 2 — Network Structure")
    print("-" * 40)
    structure = respira_network.get_network_structure()
    print(f"  Nodes : {structure['total_nodes']}")
    print(f"  Edges : {structure['total_edges']}")

    # Test 3: Disease similarity
    print(f"\nTest 3 — Top 5 Disease Similarities (Cosine)")
    print("-" * 40)
    sims = respira_network.disease_similarity()
    for s in sims[:5]:
        print(f"  {s['disease_1']:<15} ↔ {s['disease_2']:<15} {s['similarity_pct']:>8}  {s['interpretation']}")

    # Test 4: Markov Blanket
    print(f"\nTest 4 — Markov Blanket of Pneumonia")
    print("-" * 40)
    mb = respira_network.get_markov_blanket("Pneumonia")
    for s in mb["markov_blanket"][:5]:
        print(f"  {s['symptom']:<25} P={s['probability']:.3f}  [{s['strength']}]")

    print(f"\n✓ Phase 7 Bayesian Network complete!")
