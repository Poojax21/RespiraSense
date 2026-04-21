<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.100+-green?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=white" />
  <img src="https://img.shields.io/badge/AI-Bayesian_Inference-purple" />
  <img src="https://img.shields.io/badge/License-Educational-orange" />
</p>

# 🫁 RespiraSense AI — Deep Clinical Diagnosis Assistant

> **An AI-powered explainable respiratory disease diagnosis system** that combines **Bayesian inference**, **symbolic logic rules**, **Explainable AI (XAI)**, **personalized risk profiling**, **adaptive clinical interviewing**, and **emergency detection** into a single, interactive medical decision-support platform.

---

## 📌 Problem Statement

**Respiratory diseases** (Pneumonia, COVID-19, Asthma, Tuberculosis, Bronchitis, Influenza, Common Cold) affect **millions globally** and share overlapping symptoms — making accurate differential diagnosis extremely challenging.

### Key Problems in Current Systems

| Problem | Impact |
|---------|--------|
| 🏥 **Symptom Overlap** | Fever + Cough can be Pneumonia, Flu, COVID, or TB — doctors struggle to differentiate |
| 🧑‍⚕️ **One-Size-Fits-All** | Existing tools ignore patient context (age, smoking, pollution, season) |
| ⏱️ **No Timeline Analysis** | Current systems treat all symptoms as appearing simultaneously |
| 🤷 **Black-Box AI** | Most AI tools give a prediction with zero explanation |
| 🚨 **No Urgency Detection** | Systems rank diseases but don't flag emergencies |
| ❌ **No Actionable Output** | Diagnosis with no "what to do next" is incomplete |

---

## 💡 Our Solution — RespiraSense AI

RespiraSense AI is a **context-aware, explainable, personalized** clinical diagnosis assistant that doesn't just predict diseases — it **explains why**, **adapts to the patient**, and **recommends next steps**.

### What Makes It Different?

```
Traditional Symptom Checker          →    RespiraSense AI
─────────────────────────────        ─    ──────────────────────
Static symptom input                 →    Adaptive AI interview (asks smart questions)
Same result for everyone             →    Personalized by age, smoking, pollution, season
"You might have Pneumonia"           →    "Pneumonia (46%) because Chest Pain (+11.7%) and Fever (+9%)"
No urgency awareness                 →    "🚨 EMERGENCY: SpO2 is 89%. Go to hospital NOW"
No actionable output                 →    "Get Chest X-ray, consult pulmonologist"
Black-box prediction                 →    Full XAI: decision path, what-if, SHAP-style bars
```

---

## 🧠 How Our AI Inference Works

### 1. Bayesian Inference Engine (Core)

The mathematical foundation of our system:

```
P(Disease | Symptoms) = P(Symptoms | Disease) × P(Disease)
                        ─────────────────────────────────
                                  P(Symptoms)
```

**In plain English:** _"Given that the patient has Fever + Cough + Chest Pain, how likely is each of the 7 diseases?"_

We maintain a **7×10 Conditional Probability Table (CPT)** — `P(Symptom | Disease)` — derived from medical literature:

```
                 Fever  Cough   SOB  ChestP  Wheeze  Fatigue  SoreT  RNose  LoSmell  PersC
Pneumonia        0.80   0.75   0.85   0.70   0.20    0.70    0.20   0.10    0.05    0.60
Influenza        0.90   0.80   0.40   0.30   0.15    0.85    0.70   0.65    0.20    0.30
Asthma           0.15   0.75   0.90   0.30   0.95    0.60    0.10   0.20    0.05    0.70
COVID-19         0.75   0.65   0.75   0.40   0.15    0.80    0.40   0.30    0.85    0.50
Bronchitis       0.40   0.90   0.60   0.45   0.55    0.65    0.30   0.25    0.05    0.85
Tuberculosis     0.70   0.85   0.70   0.55   0.20    0.75    0.15   0.10    0.05    0.90
Common Cold      0.30   0.70   0.15   0.10   0.10    0.50    0.80   0.85    0.30    0.20
```

### 2. Personalized Prior Adjustment

Unlike static systems, we **dynamically modify the prior probabilities** based on patient context:

```python
# A 70-year-old smoker in a polluted city:
Pneumonia prior:  0.08 × 1.3 (smoker) × 2.5 (elderly)  = 0.26  (3.25× increase!)
Asthma prior:     0.12 × 2.0 (pollution)                = 0.24  (2× increase!)
Bronchitis prior: 0.20 × 1.8 (smoker) × 1.5 (pollution) = 0.54  (2.7× increase!)
```

### 3. Information Gain (Adaptive Questioning)

We use **Shannon Entropy reduction** to determine the most discriminative next question:

```
Information Gain(Symptom) = H(Disease) - H(Disease | Symptom)

H = -Σ P(D) × log₂(P(D))   (Shannon Entropy)
```

**Result:** If a patient has Fever, the AI asks _"Do you have Loss of Smell?"_ because it has the highest Information Gain (20.1%) — it maximally differentiates COVID-19 from other febrile diseases.

### 4. Symbolic Logic Rules (26 Rules)

Medical knowledge encoded as logical rules that complement Bayesian inference:

```
∀x: Fever(x) ∧ Cough(x) ∧ SOB(x)        → Pneumonia(x)    [confidence: 85%]
∀x: Cough(x) ∧ Wheezing(x)               → Asthma(x)       [confidence: 80%]
∀x: Fever(x) ∧ LossOfSmell(x)            → COVID-19(x)     [confidence: 90%]
∀x: PersistentCough(x) ∧ Fatigue(x)      → Tuberculosis(x) [confidence: 75%]
```

### 5. Emergency Red-Flag Detection

Hardcoded clinical rules that **override** standard Bayesian scoring:

```
IF SpO2 < 92%          → CRITICAL: "Immediate emergency care required!"
IF SpO2 < 94%          → WARNING:  "Oxygen is low. Monitor closely."
IF ChestPain + SOB     → WARNING:  "Consult a doctor immediately."
```

---

## 📁 Project Structure

```
RespiraSense-AI/
│
├── main.py                          ← Entry point — starts FastAPI server on port 8000
├── requirements.txt                 ← All Python dependencies
├── start.bat                        ← One-click startup script (Windows)
├── .env / .env.example              ← Environment configuration
│
├── ai_engine/                       ← 🧠 CORE AI SYSTEM
│   ├── bayesian_model/
│   │   └── bayesian_engine.py       ← Bayesian inference, personalization, info gain,
│   │                                   emergency detection, differential comparison
│   ├── logic_engine/
│   │   └── rule_engine.py           ← 26 medical logic rules + chain reasoning
│   ├── explainability/
│   │   └── xai_module.py            ← SHAP values, counterfactuals, symptom influence,
│   │                                   diagnostic pathways
│   └── inference_engine/            ← Hybrid reasoning orchestrator
│
├── backend/                         ← 🌐 REST API LAYER
│   ├── api/
│   │   ├── routes.py                ← POST /predict, POST /clinical/next-question,
│   │   │                               POST /counterfactual, GET /health
│   │   └── visualization_routes.py  ← GET /viz/heatmap, /viz/network, /viz/similarity,
│   │                                   POST /viz/shap, /viz/pathway, /viz/counterfactual
│   ├── models/
│   │   ├── schemas.py               ← Pydantic schemas (PatientProfile, SensorData,
│   │   │                               EmergencyAlert, DiagnosisRequest/Response, etc.)
│   │   └── models.py                ← SQLAlchemy ORM models
│   └── services/                    ← Business logic layer
│
├── frontend/                        ← 🎨 SINGLE-PAGE REACT UI
│   └── RespiraSense-AI-UI.html      ← Complete clinical interface (React 18, pure SVG charts)
│
├── database/                        ← 💾 DATA PERSISTENCE
│   ├── mongodb_connection.py        ← MongoDB connection manager
│   ├── mongo_queries.py             ← Dashboard statistics queries
│   ├── connection.py                ← PostgreSQL connection (alternative)
│   └── schema.sql                   ← SQL schema definitions
│
├── dataset/                         ← 📊 TRAINING DATA
│   ├── raw_data/                    ← Original medical CSV datasets
│   └── cleaned_data/                ← Processed/validated datasets
│
└── uploads/                         ← Temporary file storage
```

---

## 📱 Application Pages & Features

### Page 1: 🔐 Privacy & Consent Screen
| What | Why |
|------|-----|
| AI disclaimer | Responsible AI — clearly states this is NOT a substitute for doctors |
| Data privacy notice | All processing is local, no data sent to external servers |
| One-click consent | User must acknowledge before accessing the system |

**Why it's necessary:** Healthcare AI MUST have ethical safeguards. GDPR/HIPAA awareness is critical for any medical system. Judges and evaluators look for responsible AI practices.

---

### Page 2: 🩺 Clinical Workspace (Main Page)

The main diagnosis interface with **4 integrated sections:**

#### Section A: Patient Profile
| Field | Purpose | Risk Impact |
|-------|---------|-------------|
| **Age** | Elderly (>65) have higher Pneumonia risk | 2.5× multiplier |
| **Gender** | Epidemiological baseline | Context-aware |
| **Smoking History** | Directly increases Bronchitis, Pneumonia | 1.8× Bronchitis |
| **Location** | High pollution → Asthma, Bronchitis risk | 2.0× Asthma |
| **Season** | Winter → Flu, Monsoon → Cold | 1.6× Influenza |

**Why it's necessary:** A 70-year-old smoker in Delhi has a *completely different* risk profile than a 20-year-old non-smoker in a rural area. One-size-fits-all diagnosis is medically irresponsible.

#### Section B: Wearable Sensor Integration
| Sensor | Threshold | Action |
|--------|-----------|--------|
| **SpO2** | < 92% | 🚨 CRITICAL emergency alert |
| **SpO2** | < 94% | ⚠️ Warning — monitor closely |
| **Heart Rate** | Context input | Adjusts urgency scoring |
| **Temperature** | Context input | Confirms fever severity |

**Why it's necessary:** Wearable health data is the future of telemedicine. SpO2 under 92% is a **life-threatening emergency** — the system must detect and escalate this instantly.

#### Section C: Symptom Selection + Timeline
- **10 respiratory symptoms** with toggle buttons
- **Editable timeline** — set onset day for each symptom (Day 1, Day 3, etc.)
- Timeline data feeds into the Bayesian engine to weight symptom importance

**Why it's necessary:** Symptoms appearing on Day 1 vs Day 7 tell completely different clinical stories. Pneumonia typically progresses from fever → cough → SOB over 3-5 days. Static symptom lists miss this critical temporal pattern.

#### Section D: Adaptive AI Interview
- AI asks the **most discriminative** next question using Information Gain
- Example: If patient has Fever, AI asks "Do you have Loss of Smell?" (20.1% IG)
- "Yes/No" buttons let users add symptoms conversationally

**Why it's necessary:** Real doctors don't use checkboxes — they ask targeted questions based on what they already know. This simulates actual clinical workflow and dramatically improves diagnostic accuracy.

---

### Page 3: 📊 Diagnosis Results (Right Panel)

| Component | Description |
|-----------|-------------|
| 🚨 **Emergency Banner** | Animated red/orange alert for critical findings |
| 🎯 **Confidence Ring** | Shows model confidence (e.g., 46.3%) with uncertainty flag |
| ⚡ **Risk Factor Cards** | Shows personalization multipliers (1.8× Smoking, 2.5× Elderly) |
| 🧬 **Differential Table** | Head-to-head comparison: Pneumonia vs Bronchitis across key features |
| 📊 **Probability Bars** | All 7 diseases ranked with animated bars |
| 🔍 **XAI Explanation** | Per-symptom contribution bars (+11.7% Chest Pain, -1.0% Cough) |
| 🛤️ **Decision Path** | Step-by-step probability build-up from Prior → Final |
| ⚖️ **Logic Rules** | Which medical rules triggered (IF Fever AND Cough → Pneumonia) |
| 🧪 **Next Steps** | Actionable guidance: "Get Chest X-ray", "Consult Pulmonologist" |
| 🔄 **What-If Analysis** | Remove any symptom → see how diagnosis changes |

---

### Page 4: 📊 Visualize Tab

| Visualization | Purpose |
|---------------|---------|
| **CPT Heatmap** | 7×10 color matrix showing P(Symptom\|Disease) — darker = higher probability |
| **Disease Similarity** | Cosine similarity between disease profiles — explains why diseases are confused |
| **Radar Chart** | Overlapping symptom polygons for all 7 diseases — visual differential diagnosis |

**Why it's necessary:** Visualization transforms abstract Bayesian math into intuitive understanding. Medical students and judges can instantly see *why* Pneumonia and Bronchitis are hard to distinguish (94% cosine similarity).

---

### Page 5: 🕸️ Network Tab

| Feature | Description |
|---------|-------------|
| **Bayesian Network Graph** | Interactive nodes (diseases + symptoms) with weighted edges |
| **Click-to-Explore** | Click any disease node to see its symptom connections |
| **Statistics** | Total nodes, edges, and connection strengths |

**Why it's necessary:** This is the visual representation of the entire AI knowledge base. It shows the probabilistic relationships that drive every diagnosis.

---

### Page 6: 📋 Dashboard Tab

| Widget | Description |
|--------|-------------|
| **Stats Cards** | Diseases modeled (7), Symptoms tracked (10), Logic Rules (26), Features (14) |
| **Prior Distribution** | Bar chart showing baseline disease prevalence |
| **System Health** | Live API status, AI engine status, active features list |

---

## 🛠️ Technology Stack

| Technology | Purpose | Why This Choice |
|------------|---------|-----------------|
| **Python 3.10** | Backend language | Rich scientific computing ecosystem (NumPy) |
| **FastAPI** | REST API framework | Async, auto-docs (Swagger), Pydantic validation |
| **NumPy** | Matrix operations | CPT matrix multiplication, probability computation |
| **Pydantic** | Data validation | Type-safe request/response schemas |
| **React 18** | Frontend UI | Component-based, reactive state management |
| **Pure SVG** | Charts & visualizations | Zero dependencies, pixel-perfect rendering |
| **MongoDB** | Prediction storage | Flexible schema for evolving data models |
| **Uvicorn** | ASGI server | Production-grade async Python server |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Run full clinical diagnosis with profile, timeline, sensors |
| `POST` | `/clinical/next-question` | Get AI-suggested next questions (Information Gain) |
| `POST` | `/counterfactual` | What-if: "What happens without this symptom?" |
| `GET` | `/health` | System health check + active features list |
| `GET` | `/symptoms` | List all 10 recognized symptoms |
| `GET` | `/viz/heatmap` | CPT probability heatmap data |
| `GET` | `/viz/network` | Bayesian network graph (D3-compatible) |
| `GET` | `/viz/similarity` | Disease cosine similarity matrix |
| `GET` | `/viz/all-profiles` | Radar chart data for all diseases |
| `GET` | `/viz/stats-summary` | Dashboard statistics |
| `POST` | `/viz/shap` | SHAP waterfall chart data |
| `POST` | `/viz/pathway` | Diagnostic probability pathway |

---

## 🚀 Quick Start

### Option 1: One-Click (Windows)
```batch
start.bat
```

### Option 2: Manual Setup
```bash
# 1. Create virtual environment
python -m venv venv_310
venv_310\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start server
python main.py

# 4. Open browser
# → http://localhost:8000       (Clinical UI)
# → http://localhost:8000/docs  (Swagger API docs)
```

---

## 📊 Feature Summary (14 Clinical Features)

| # | Feature | Category | Status |
|---|---------|----------|--------|
| 1 | Personalised Diagnosis (Age, Smoking, Location) | Core AI | ✅ |
| 2 | Symptom Timeline Tracker | Clinical Workflow | ✅ |
| 3 | Emergency Detection (Red Flags, SpO2) | Patient Safety | ✅ |
| 4 | Confidence Calibration + Uncertainty Flag | Trust & Transparency | ✅ |
| 5 | Differential Diagnosis Comparator | Clinical Decision Support | ✅ |
| 6 | Season/Context-Aware Priors | Epidemiological Intelligence | ✅ |
| 7 | Wearable Sensor Integration (SpO2, HR, Temp) | IoT/Telemedicine | ✅ |
| 8 | Next-Step Guidance | Actionable Output | ✅ |
| 9 | Disease Similarity Analysis | Medical Education | ✅ |
| 10 | Adaptive AI Interview (Information Gain) | Clinical Workflow | ✅ |
| 11 | Privacy & Ethics Consent | Responsible AI | ✅ |
| 12 | XAI Explanation (SHAP, Counterfactuals) | Explainability | ✅ |
| 13 | Decision Path Visualization | Explainability | ✅ |
| 14 | What-If Analysis | Clinical Reasoning | ✅ |

---

## 🎓 Disclaimer

> **This system is built for research and educational purposes only.**
> It is **NOT** a replacement for professional medical diagnosis.
> Always consult a licensed physician for medical decisions.

---

<p align="center">
  Built with ❤️ for advancing AI in Healthcare
</p>
