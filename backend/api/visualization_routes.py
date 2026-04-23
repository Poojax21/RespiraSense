# ============================================================
# backend/api/visualization_routes.py — Phase 10
# ============================================================
# VISUALIZATION API — Serves chart data to the React frontend
#
# ENDPOINTS:
#   GET  /viz/network          → Bayesian network graph (D3/Plotly)
#   GET  /viz/heatmap          → CPT probability heatmap data
#   GET  /viz/similarity       → Disease similarity matrix
#   POST /viz/probability-bars → Bar chart for a prediction
#   POST /viz/pathway          → Diagnostic pathway chart
#   POST /viz/shap             → SHAP waterfall chart data
#   POST /viz/counterfactual   → What-if comparison chart
#   GET  /viz/disease-profile  → Radar chart per disease
#   GET  /viz/stats-summary    → Dashboard summary stats
#
# All endpoints return JSON that the frontend renders with
# Recharts / Plotly / D3.js
# ============================================================

from fastapi import APIRouter, HTTPException
from typing import List, Optional, Dict
from pydantic import BaseModel
import numpy as np

# AI Engine imports
from ai_engine.bayesian_model.bayesian_engine import (
    bayesian_engine, SYMPTOMS, DISEASES, CPT, PRIORS
)
from ai_engine.explainability.xai_module      import xai_module
from ai_engine.logic_engine.rule_engine       import rule_engine

# MongoDB (optional)
try:
    from database.mongodb_connection import get_database
    from database.mongo_queries       import get_dashboard_stats
    MONGODB_AVAILABLE = True
except Exception as e:
    print(f"MongoDB not available: {e}. Using fallback mode.")
    MONGODB_AVAILABLE = False

viz_router = APIRouter(prefix="/viz", tags=["Visualization"])


# ============================================================
# REQUEST SCHEMAS
# ============================================================

class SymptomsRequest(BaseModel):
    symptoms:       List[str]
    target_disease: Optional[str] = None

class CounterfactualVizRequest(BaseModel):
    symptoms:       List[str]
    remove_symptom: str
    target_disease: str


# ============================================================
# COLORS & CONSTANTS
# ============================================================

DISEASE_COLORS = {
    "Pneumonia":    "#ef4444",
    "Influenza":    "#f59e0b",
    "Asthma":       "#3b82f6",
    "COVID-19":     "#8b5cf6",
    "Bronchitis":   "#10b981",
    "Tuberculosis": "#6366f1",
    "Common Cold":  "#64748b",
}

SEVERITY_COLORS = {
    "strong":    "#22c55e",
    "moderate":  "#f59e0b",
    "weak":      "#64748b",
    "negative":  "#ef4444",
}


# ============================================================
# GET /viz/network — Bayesian Network Graph
# ============================================================
@viz_router.get("/network")
async def get_network_viz():
    """
    Returns Bayesian network as D3-compatible graph data.

    Format:
    {
      "nodes": [{"id", "label", "type", "color", "size", "prior"}],
      "edges": [{"source", "target", "weight", "color"}],
      "stats": {...}
    }
    """
    nodes = []
    edges = []

    # Disease nodes — size proportional to prior probability
    for disease in DISEASES:
        nodes.append({
            "id":    f"d_{disease.replace(' ', '_').replace('-', '_')}",
            "label": disease,
            "type":  "disease",
            "color": DISEASE_COLORS.get(disease, "#8b5cf6"),
            "size":  int(20 + PRIORS[disease] * 80),
            "prior": PRIORS[disease],
            "prior_pct": f"{PRIORS[disease]*100:.1f}%",
            "group": "disease"
        })

    # Symptom nodes
    for symptom in SYMPTOMS:
        nodes.append({
            "id":    f"s_{symptom.replace(' ', '_')}",
            "label": symptom,
            "type":  "symptom",
            "color": "#334155",
            "size":  14,
            "group": "symptom"
        })

    # Edges — Disease → Symptom with weight threshold
    for i, disease in enumerate(DISEASES):
        for j, symptom in enumerate(SYMPTOMS):
            weight = float(CPT[i][j])
            if weight >= 0.4:
                # Color fades from disease color based on weight
                edges.append({
                    "source": f"d_{disease.replace(' ', '_').replace('-', '_')}",
                    "target": f"s_{symptom.replace(' ', '_')}",
                    "weight": round(weight, 3),
                    "label":  f"{weight:.0%}",
                    "color":  DISEASE_COLORS.get(disease, "#8b5cf6"),
                })

    return {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "total_nodes":    len(nodes),
            "disease_nodes":  len(DISEASES),
            "symptom_nodes":  len(SYMPTOMS),
            "total_edges":    len(edges),
            "min_weight":     0.4,
        }
    }


# ============================================================
# GET /viz/heatmap — CPT Probability Heatmap
# ============================================================
@viz_router.get("/heatmap")
async def get_heatmap_viz():
    """
    Returns the CPT matrix as heatmap-ready data.
    Each cell = P(Symptom | Disease).

    Format for Recharts or custom heatmap:
    {
      "matrix": [[{disease, symptom, value, color}]],
      "diseases": [...],
      "symptoms": [...],
      "scale": {min, max}
    }
    """
    matrix = []
    flat_cells = []

    for i, disease in enumerate(DISEASES):
        row = []
        for j, symptom in enumerate(SYMPTOMS):
            val = float(CPT[i][j])

            # Color intensity based on probability
            intensity  = int(val * 255)
            color_hex  = f"#{intensity:02x}{int(val*180):02x}ff"

            cell = {
                "disease":     disease,
                "symptom":     symptom,
                "value":       round(val, 3),
                "percentage":  f"{val*100:.0f}%",
                "color":       color_hex,
                "disease_idx": i,
                "symptom_idx": j,
                "strength": (
                    "Very High" if val > 0.8 else
                    "High"      if val > 0.6 else
                    "Medium"    if val > 0.4 else
                    "Low"       if val > 0.2 else
                    "Very Low"
                )
            }
            row.append(cell)
            flat_cells.append(cell)
        matrix.append(row)

    # Short symptom labels for display
    short_labels = {
        "Fever":               "Fever",
        "Cough":               "Cough",
        "Shortness of Breath": "SOB",
        "Chest Pain":          "Chest Pain",
        "Wheezing":            "Wheeze",
        "Fatigue":             "Fatigue",
        "Sore Throat":         "Sore Thr.",
        "Runny Nose":          "Runny N.",
        "Loss of Smell":       "Loss Smell",
        "Persistent Cough":    "Pers. Cough",
    }

    return {
        "matrix":       matrix,
        "flat":         flat_cells,
        "diseases":     DISEASES,
        "symptoms":     SYMPTOMS,
        "short_labels": short_labels,
        "colors":       DISEASE_COLORS,
        "scale":        {"min": float(CPT.min()), "max": float(CPT.max())},
        "stats": {
            "highest_prob": {
                "disease": DISEASES[int(np.argmax(CPT) // len(SYMPTOMS))],
                "symptom": SYMPTOMS[int(np.argmax(CPT) % len(SYMPTOMS))],
                "value":   float(CPT.max())
            },
            "lowest_prob": {
                "disease": DISEASES[int(np.argmin(CPT) // len(SYMPTOMS))],
                "symptom": SYMPTOMS[int(np.argmin(CPT) % len(SYMPTOMS))],
                "value":   float(CPT.min())
            },
            "mean": round(float(CPT.mean()), 3)
        }
    }


# ============================================================
# GET /viz/similarity — Disease Similarity Matrix
# ============================================================
@viz_router.get("/similarity")
async def get_similarity_viz():
    """
    Returns cosine similarity matrix between diseases.
    High similarity = similar symptom profiles = hard to distinguish.
    """
    n      = len(DISEASES)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            dot    = np.dot(CPT[i], CPT[j])
            norm_i = np.linalg.norm(CPT[i])
            norm_j = np.linalg.norm(CPT[j])
            matrix[i][j] = dot / (norm_i * norm_j) if norm_i and norm_j else 0

    # Build pairs list (upper triangle)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(matrix[i][j])
            pairs.append({
                "disease_1":      DISEASES[i],
                "disease_2":      DISEASES[j],
                "similarity":     round(sim, 4),
                "similarity_pct": f"{sim*100:.1f}%",
                "color_1":        DISEASE_COLORS.get(DISEASES[i], "#64748b"),
                "color_2":        DISEASE_COLORS.get(DISEASES[j], "#64748b"),
                "difficulty":     (
                    "Very Hard to Distinguish" if sim > 0.90 else
                    "Hard to Distinguish"      if sim > 0.80 else
                    "Moderate"                 if sim > 0.65 else
                    "Easy to Distinguish"
                )
            })

    pairs.sort(key=lambda x: x["similarity"], reverse=True)

    # Full grid for heatmap rendering
    grid = []
    for i in range(n):
        for j in range(n):
            grid.append({
                "x":          DISEASES[j],
                "y":          DISEASES[i],
                "value":      round(float(matrix[i][j]), 4),
                "percentage": f"{matrix[i][j]*100:.1f}%"
            })

    return {
        "pairs":   pairs,
        "grid":    grid,
        "diseases":DISEASES,
        "colors":  DISEASE_COLORS,
        "top_similar": pairs[:3],
    }


# ============================================================
# POST /viz/probability-bars — Prediction Bar Chart
# ============================================================
@viz_router.post("/probability-bars")
async def get_probability_bars(request: SymptomsRequest):
    """
    Returns ranked disease probabilities for bar chart rendering.
    Includes colors, percentage labels, and confidence tier.
    """
    symptoms = request.symptoms
    if not symptoms:
        raise HTTPException(status_code=400, detail="Provide at least one symptom")

    ranked = bayesian_engine.rank_diseases(symptoms)

    bars = []
    for r in ranked:
        bars.append({
            "disease":     r["disease"],
            "probability": r["probability"],
            "percentage":  r["percentage"],
            "color":       DISEASE_COLORS.get(r["disease"], "#64748b"),
            "tier": (
                "High"     if r["probability"] > 0.40 else
                "Moderate" if r["probability"] > 0.20 else
                "Low"      if r["probability"] > 0.08 else
                "Unlikely"
            ),
            "bar_width": round(r["probability"] * 100, 1)
        })

    return {
        "bars":        bars,
        "top_disease": bars[0]["disease"],
        "top_prob":    bars[0]["probability"],
        "symptoms":    symptoms,
        "chart_title": f"Disease Probabilities — {', '.join(symptoms[:3])}{'...' if len(symptoms) > 3 else ''}"
    }


# ============================================================
# POST /viz/pathway — Diagnostic Pathway Chart
# ============================================================
@viz_router.post("/pathway")
async def get_pathway_viz(request: SymptomsRequest):
    """
    Returns step-by-step probability pathway.
    Shows how probability builds as symptoms are added.
    Perfect for a line/area chart.
    """
    symptoms       = request.symptoms
    target_disease = request.target_disease

    if not symptoms:
        raise HTTPException(status_code=400, detail="Provide at least one symptom")

    # Determine target disease
    if not target_disease:
        ranked         = bayesian_engine.rank_diseases(symptoms)
        target_disease = ranked[0]["disease"]

    pathway = xai_module.diagnostic_pathway(symptoms, target_disease)

    # Format for Recharts LineChart
    chart_data = []
    for step in pathway["pathway"]:
        chart_data.append({
            "step":        step["step"],
            "symptom":     step["symptom"],
            "probability": round(step["probability"] * 100, 1),
            "delta":       round(step["delta"] * 100, 1),
            "delta_pct":   step["delta_pct"],
            "label":       f"Step {step['step']}: {step['symptom']}"
        })

    return {
        "chart_data":        chart_data,
        "target_disease":    target_disease,
        "disease_color":     DISEASE_COLORS.get(target_disease, "#8b5cf6"),
        "final_probability": round(pathway["final_probability"] * 100, 1),
        "key_symptom":       pathway["key_symptom"],
        "biggest_jump":      pathway["biggest_jump"],
    }


# ============================================================
# POST /viz/shap — SHAP Waterfall Chart Data
# ============================================================
@viz_router.post("/shap")
async def get_shap_viz(request: SymptomsRequest):
    """
    Returns SHAP values formatted for a waterfall chart.
    Shows how each symptom pushes the prediction up or down.
    """
    symptoms       = request.symptoms
    target_disease = request.target_disease

    if not symptoms:
        raise HTTPException(status_code=400, detail="Provide symptoms")

    if not target_disease:
        ranked         = bayesian_engine.rank_diseases(symptoms)
        target_disease = ranked[0]["disease"]

    shap_vals  = xai_module.shap_values(symptoms, target_disease)
    influences = xai_module.symptom_influence(symptoms, target_disease)

    # Build waterfall chart data
    waterfall = []
    running   = PRIORS.get(target_disease, 0.1)

    # Start bar
    waterfall.append({
        "name":    "Prior",
        "value":   round(running * 100, 1),
        "start":   0,
        "end":     round(running * 100, 1),
        "type":    "base",
        "color":   "#475569"
    })

    # Each symptom contribution
    for inf in influences:
        impact     = inf["impact"]
        start      = round(running * 100, 1)
        running   += impact
        end        = round(running * 100, 1)

        waterfall.append({
            "name":    inf["symptom"],
            "value":   round(impact * 100, 1),
            "start":   start,
            "end":     end,
            "type":    "positive" if impact >= 0 else "negative",
            "color":   "#22c55e" if impact >= 0 else "#ef4444",
            "pct":     inf["impact_pct"],
            "strength":inf["strength"]
        })

    # Final bar
    waterfall.append({
        "name":  "Final",
        "value": round(running * 100, 1),
        "start": 0,
        "end":   round(running * 100, 1),
        "type":  "total",
        "color": DISEASE_COLORS.get(target_disease, "#8b5cf6")
    })

    return {
        "waterfall":       waterfall,
        "shap_values":     shap_vals,
        "influences":      influences,
        "target_disease":  target_disease,
        "disease_color":   DISEASE_COLORS.get(target_disease, "#8b5cf6"),
        "prior":           PRIORS.get(target_disease, 0.1),
        "final_prob":      round(running * 100, 1),
    }


# ============================================================
# POST /viz/counterfactual — What-If Chart Data
# ============================================================
@viz_router.post("/counterfactual")
async def get_counterfactual_viz(request: CounterfactualVizRequest):
    """
    Returns before/after comparison data for counterfactual chart.
    """
    cf = xai_module.counterfactual(
        symptoms       = request.symptoms,
        remove_symptom = request.remove_symptom,
        target_disease = request.target_disease
    )

    # All diseases before and after removal
    ranked_before = bayesian_engine.rank_diseases(request.symptoms)
    ranked_after  = bayesian_engine.rank_diseases(
        [s for s in request.symptoms if s != request.remove_symptom]
    )

    # Build comparison data for grouped bar chart
    comparison = []
    after_dict  = {r["disease"]: r["probability"] for r in ranked_after}

    for r in ranked_before:
        prob_before = r["probability"]
        prob_after  = after_dict.get(r["disease"], 0.0)
        delta       = prob_after - prob_before

        comparison.append({
            "disease":      r["disease"],
            "before":       round(prob_before * 100, 1),
            "after":        round(prob_after  * 100, 1),
            "delta":        round(delta * 100, 1),
            "delta_pct":    f"{'+' if delta >= 0 else ''}{delta*100:.1f}%",
            "color":        DISEASE_COLORS.get(r["disease"], "#64748b"),
        })

    return {
        "comparison":       comparison,
        "counterfactual":   cf,
        "symptom_removed":  request.remove_symptom,
        "target_disease":   request.target_disease,
        "disease_color":    DISEASE_COLORS.get(request.target_disease, "#8b5cf6"),
        "chart_title":      f"What-If: Without '{request.remove_symptom}'"
    }


# ============================================================
# GET /viz/disease-profile — Radar Chart Data
# ============================================================
@viz_router.get("/disease-profile/{disease_name}")
async def get_disease_profile(disease_name: str):
    """
    Returns symptom probability profile for one disease.
    Perfect for a radar/spider chart.
    """
    if disease_name not in DISEASES:
        raise HTTPException(
            status_code=404,
            detail=f"Disease '{disease_name}' not found. Valid: {DISEASES}"
        )

    d_idx = DISEASES.index(disease_name)

    radar_data = []
    for j, symptom in enumerate(SYMPTOMS):
        val = float(CPT[d_idx][j])
        radar_data.append({
            "symptom":    symptom,
            "value":      round(val * 100, 1),
            "raw":        round(val, 3),
            "fullMark":   100
        })

    # Top 3 distinctive symptoms (highest probability)
    top_symptoms = sorted(radar_data, key=lambda x: x["value"], reverse=True)[:3]

    return {
        "disease":      disease_name,
        "color":        DISEASE_COLORS.get(disease_name, "#8b5cf6"),
        "prior":        PRIORS[disease_name],
        "radar_data":   radar_data,
        "top_symptoms": top_symptoms,
        "icd_codes": {
            "Pneumonia":   "J18",
            "Influenza":   "J11",
            "Asthma":      "J45",
            "COVID-19":    "U07",
            "Bronchitis":  "J40",
            "Tuberculosis":"A15",
            "Common Cold": "J00",
        }.get(disease_name, "???")
    }


# ============================================================
# GET /viz/all-profiles — All Disease Radar Profiles
# ============================================================
@viz_router.get("/all-profiles")
async def get_all_profiles():
    """Returns radar chart data for ALL diseases at once"""
    profiles = []
    for disease in DISEASES:
        d_idx = DISEASES.index(disease)
        radar = []
        for j, symptom in enumerate(SYMPTOMS):
            radar.append({
                "symptom": symptom,
                "value":   round(float(CPT[d_idx][j]) * 100, 1),
                "fullMark":100
            })
        profiles.append({
            "disease": disease,
            "color":   DISEASE_COLORS.get(disease, "#8b5cf6"),
            "prior":   PRIORS[disease],
            "radar":   radar
        })
    return {"profiles": profiles, "symptoms": SYMPTOMS}


# ============================================================
# GET /viz/stats-summary — Dashboard Statistics
# ============================================================
@viz_router.get("/stats-summary")
async def get_stats_summary():
    """
    Returns all statistics needed for the dashboard overview.
    Combines MongoDB stats + AI engine stats.
    """
    # AI stats
    ai_stats = {
        "diseases_modeled":   len(DISEASES),
        "symptoms_tracked":   len(SYMPTOMS),
        "rules_loaded":       len(rule_engine.rules),
        "rule_chains":        len(rule_engine.chains),
        "avg_confidence":     rule_engine.get_stats()["avg_confidence"],
        "cpt_matrix_size":    f"{len(DISEASES)}×{len(SYMPTOMS)}",
        "cpt_mean_prob":      round(float(CPT.mean()), 3),
    }

    # MongoDB stats
    db_stats = {}
    try:
        db       = get_database()
        db_stats = get_dashboard_stats(db)
    except Exception:
        db_stats = {"total_predictions": 0, "db_status": "unavailable"}

    # Disease prior distribution for pie chart
    pie_data = [
        {
            "name":  disease,
            "value": round(PRIORS[disease] * 100, 1),
            "color": DISEASE_COLORS.get(disease, "#64748b")
        }
        for disease in DISEASES
    ]

    # Top distinctive symptoms per disease
    distinctive = []
    for i, disease in enumerate(DISEASES):
        top_j  = int(np.argmax(CPT[i]))
        distinctive.append({
            "disease":       disease,
            "top_symptom":   SYMPTOMS[top_j],
            "probability":   round(float(CPT[i][top_j]), 3),
            "color":         DISEASE_COLORS.get(disease, "#64748b")
        })

    return {
        "ai_stats":    ai_stats,
        "db_stats":    db_stats,
        "pie_data":    pie_data,
        "distinctive": distinctive,
    }
