# ============================================================
# ai_engine/logic_engine/rule_engine.py — Phase 8
# ============================================================
# SYMBOLIC REASONING ENGINE — Medical Logic Rules
#
# MATHEMATICAL FOUNDATION:
#   First-Order Logic (FOL):
#   ∀x: Fever(x) ∧ Cough(x) ∧ LossOfSmell(x) → COVID19(x)
#
# This module implements:
#   1. Basic IF-THEN rule matching
#   2. Weighted confidence scoring
#   3. Rule chaining (rules that depend on other rules)
#   4. Contradiction detection (conflicting disease signals)
#   5. Differential diagnosis (rules that EXCLUDE diseases)
#   6. Severity scoring
#   7. Full human-readable explanations
#
# HOW TO RUN:
#   python ai_engine/logic_engine/rule_engine.py
# ============================================================

from typing import List, Dict, Set, Tuple, Optional


# ============================================================
# RULE DEFINITIONS
# ============================================================
# Each rule has:
#   rule_id     : unique identifier (R01, R02...)
#   conditions  : symptoms required (ALL or partial)
#   conclusion  : disease this points to
#   confidence  : reliability 0.0–1.0
#   weight      : importance weight for scoring
#   description : plain English explanation
#   category    : type of rule (diagnostic, exclusion, severity)
#   excludes    : diseases this rule makes LESS likely
# ============================================================

MEDICAL_RULES = [

    # ── PNEUMONIA RULES ─────────────────────────────────────
    {
        "rule_id":     "R01",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Cough", "Shortness of Breath"],
        "conclusion":  "Pneumonia",
        "confidence":  0.82,
        "weight":      1.0,
        "excludes":    ["Common Cold"],
        "description": "Classic pneumonia triad: fever + cough + breathing difficulty",
        "severity":    "high"
    },
    {
        "rule_id":     "R02",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Cough", "Chest Pain"],
        "conclusion":  "Pneumonia",
        "confidence":  0.76,
        "weight":      0.9,
        "excludes":    ["Common Cold", "Asthma"],
        "description": "Fever with productive cough and pleuritic chest pain",
        "severity":    "high"
    },
    {
        "rule_id":     "R03",
        "category":    "diagnostic",
        "conditions":  ["Shortness of Breath", "Chest Pain", "Fatigue"],
        "conclusion":  "Pneumonia",
        "confidence":  0.71,
        "weight":      0.8,
        "excludes":    [],
        "description": "Lower respiratory tract involvement with systemic fatigue",
        "severity":    "high"
    },

    # ── INFLUENZA RULES ──────────────────────────────────────
    {
        "rule_id":     "R04",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Cough", "Fatigue", "Sore Throat"],
        "conclusion":  "Influenza",
        "confidence":  0.85,
        "weight":      1.0,
        "excludes":    ["Asthma", "Tuberculosis"],
        "description": "Classic flu: sudden fever, cough, fatigue, sore throat",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R05",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Cough", "Sore Throat", "Runny Nose"],
        "conclusion":  "Influenza",
        "confidence":  0.78,
        "weight":      0.9,
        "excludes":    ["Tuberculosis", "Asthma"],
        "description": "Influenza with prominent upper respiratory symptoms",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R06",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Fatigue", "Cough"],
        "conclusion":  "Influenza",
        "confidence":  0.70,
        "weight":      0.75,
        "excludes":    [],
        "description": "Acute onset fever with systemic fatigue and cough",
        "severity":    "moderate"
    },

    # ── ASTHMA RULES ─────────────────────────────────────────
    {
        "rule_id":     "R07",
        "category":    "diagnostic",
        "conditions":  ["Cough", "Wheezing", "Shortness of Breath"],
        "conclusion":  "Asthma",
        "confidence":  0.88,
        "weight":      1.0,
        "excludes":    ["Influenza", "COVID-19"],
        "description": "Asthma triad: cough + wheeze + breathlessness without fever",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R08",
        "category":    "diagnostic",
        "conditions":  ["Wheezing", "Shortness of Breath"],
        "conclusion":  "Asthma",
        "confidence":  0.80,
        "weight":      0.9,
        "excludes":    [],
        "description": "Expiratory wheeze with dyspnoea is classic obstructive airway",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R09",
        "category":    "diagnostic",
        "conditions":  ["Wheezing", "Cough", "Chest Pain"],
        "conclusion":  "Asthma",
        "confidence":  0.72,
        "weight":      0.8,
        "excludes":    [],
        "description": "Chest tightness with wheeze and cough — bronchospasm pattern",
        "severity":    "moderate"
    },

    # ── COVID-19 RULES ───────────────────────────────────────
    {
        "rule_id":     "R10",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Loss of Smell", "Cough"],
        "conclusion":  "COVID-19",
        "confidence":  0.92,
        "weight":      1.2,
        "excludes":    ["Common Cold", "Influenza"],
        "description": "Pathognomonic COVID-19: anosmia (loss of smell) + fever + cough",
        "severity":    "high"
    },
    {
        "rule_id":     "R11",
        "category":    "diagnostic",
        "conditions":  ["Loss of Smell", "Fatigue", "Fever"],
        "conclusion":  "COVID-19",
        "confidence":  0.88,
        "weight":      1.1,
        "excludes":    ["Asthma", "Bronchitis"],
        "description": "Anosmia with systemic symptoms strongly indicates COVID-19",
        "severity":    "high"
    },
    {
        "rule_id":     "R12",
        "category":    "diagnostic",
        "conditions":  ["Loss of Smell", "Shortness of Breath"],
        "conclusion":  "COVID-19",
        "confidence":  0.85,
        "weight":      1.0,
        "excludes":    [],
        "description": "Anosmia with respiratory compromise — COVID-19 hallmark",
        "severity":    "high"
    },
    {
        "rule_id":     "R13",
        "category":    "diagnostic",
        "conditions":  ["Fever", "Cough", "Shortness of Breath", "Fatigue"],
        "conclusion":  "COVID-19",
        "confidence":  0.75,
        "weight":      0.9,
        "excludes":    [],
        "description": "Systemic COVID-19 presentation without specific anosmia",
        "severity":    "high"
    },

    # ── TUBERCULOSIS RULES ───────────────────────────────────
    {
        "rule_id":     "R14",
        "category":    "diagnostic",
        "conditions":  ["Persistent Cough", "Fatigue", "Fever"],
        "conclusion":  "Tuberculosis",
        "confidence":  0.80,
        "weight":      1.0,
        "excludes":    ["Common Cold", "Influenza"],
        "description": "TB hallmark: persistent cough (>3 weeks) with constitutional symptoms",
        "severity":    "high"
    },
    {
        "rule_id":     "R15",
        "category":    "diagnostic",
        "conditions":  ["Persistent Cough", "Chest Pain", "Shortness of Breath"],
        "conclusion":  "Tuberculosis",
        "confidence":  0.74,
        "weight":      0.9,
        "excludes":    [],
        "description": "Chronic pulmonary TB with progressive lung involvement",
        "severity":    "high"
    },
    {
        "rule_id":     "R16",
        "category":    "diagnostic",
        "conditions":  ["Persistent Cough", "Fatigue"],
        "conclusion":  "Tuberculosis",
        "confidence":  0.65,
        "weight":      0.75,
        "excludes":    [],
        "description": "Prolonged cough with unexplained fatigue warrants TB investigation",
        "severity":    "moderate"
    },

    # ── BRONCHITIS RULES ─────────────────────────────────────
    {
        "rule_id":     "R17",
        "category":    "diagnostic",
        "conditions":  ["Cough", "Persistent Cough", "Chest Pain"],
        "conclusion":  "Bronchitis",
        "confidence":  0.78,
        "weight":      1.0,
        "excludes":    [],
        "description": "Acute bronchitis: productive cough with chest discomfort",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R18",
        "category":    "diagnostic",
        "conditions":  ["Cough", "Shortness of Breath", "Fatigue"],
        "conclusion":  "Bronchitis",
        "confidence":  0.72,
        "weight":      0.85,
        "excludes":    [],
        "description": "Bronchitis with reduced exercise tolerance and fatigue",
        "severity":    "moderate"
    },
    {
        "rule_id":     "R19",
        "category":    "diagnostic",
        "conditions":  ["Persistent Cough", "Wheezing"],
        "conclusion":  "Bronchitis",
        "confidence":  0.75,
        "weight":      0.9,
        "excludes":    [],
        "description": "Chronic bronchitis: persistent productive cough with wheeze",
        "severity":    "moderate"
    },

    # ── COMMON COLD RULES ────────────────────────────────────
    {
        "rule_id":     "R20",
        "category":    "diagnostic",
        "conditions":  ["Sore Throat", "Runny Nose", "Cough"],
        "conclusion":  "Common Cold",
        "confidence":  0.82,
        "weight":      1.0,
        "excludes":    ["Pneumonia", "Tuberculosis"],
        "description": "Classic cold: upper respiratory triad without high fever",
        "severity":    "low"
    },
    {
        "rule_id":     "R21",
        "category":    "diagnostic",
        "conditions":  ["Runny Nose", "Sore Throat", "Fatigue"],
        "conclusion":  "Common Cold",
        "confidence":  0.75,
        "weight":      0.85,
        "excludes":    [],
        "description": "Rhinovirus common cold with mild systemic fatigue",
        "severity":    "low"
    },
    {
        "rule_id":     "R22",
        "category":    "diagnostic",
        "conditions":  ["Runny Nose", "Cough"],
        "conclusion":  "Common Cold",
        "confidence":  0.65,
        "weight":      0.7,
        "excludes":    [],
        "description": "Simple viral upper respiratory tract infection",
        "severity":    "low"
    },

    # ── EXCLUSION RULES (negative evidence) ──────────────────
    {
        "rule_id":     "E01",
        "category":    "exclusion",
        "conditions":  ["Loss of Smell"],
        "conclusion":  "NOT_Common_Cold",
        "confidence":  0.85,
        "weight":      1.0,
        "excludes":    ["Common Cold"],
        "description": "Loss of smell is rare in common cold — consider COVID-19",
        "severity":    "flag"
    },
    {
        "rule_id":     "E02",
        "category":    "exclusion",
        "conditions":  ["Wheezing"],
        "conclusion":  "NOT_Influenza",
        "confidence":  0.70,
        "weight":      0.8,
        "excludes":    ["Influenza"],
        "description": "Prominent wheezing suggests airways disease, not typical flu",
        "severity":    "flag"
    },

    # ── SEVERITY RULES ───────────────────────────────────────
    {
        "rule_id":     "S01",
        "category":    "severity",
        "conditions":  ["Shortness of Breath", "Chest Pain", "Fever"],
        "conclusion":  "URGENT",
        "confidence":  0.90,
        "weight":      1.5,
        "excludes":    [],
        "description": "⚠️ Seek immediate medical attention — possible serious infection",
        "severity":    "urgent"
    },
    {
        "rule_id":     "S02",
        "category":    "severity",
        "conditions":  ["Persistent Cough", "Chest Pain"],
        "conclusion":  "FOLLOW_UP",
        "confidence":  0.80,
        "weight":      1.2,
        "excludes":    [],
        "description": "⚠️ Symptoms lasting >3 weeks require medical evaluation",
        "severity":    "moderate"
    },
]


# ============================================================
# RULE CHAINING DEFINITIONS
# "If rule A and rule B both fire → increase confidence in D"
# ============================================================
RULE_CHAINS = [
    {
        "chain_id":       "C01",
        "required_rules": ["R10", "R11"],
        "boost_disease":  "COVID-19",
        "boost_amount":   0.15,
        "description":    "Two COVID rules firing together → very high COVID confidence"
    },
    {
        "chain_id":       "C02",
        "required_rules": ["R01", "R02"],
        "boost_disease":  "Pneumonia",
        "boost_amount":   0.12,
        "description":    "Both Pneumonia rules firing → high Pneumonia confidence"
    },
    {
        "chain_id":       "C03",
        "required_rules": ["R14", "R15"],
        "boost_disease":  "Tuberculosis",
        "boost_amount":   0.10,
        "description":    "Multiple TB indicators → elevated TB suspicion"
    },
    {
        "chain_id":       "C04",
        "required_rules": ["R07", "R08"],
        "boost_disease":  "Asthma",
        "boost_amount":   0.10,
        "description":    "Both asthma rules firing → strong asthma signal"
    },
]


class RuleEngine:
    """
    Enhanced Symbolic Reasoning Engine — Phase 8

    Implements:
      1. Rule evaluation with coverage threshold
      2. Confidence-weighted scoring per disease
      3. Rule chaining (chain boosts)
      4. Contradiction detection
      5. Exclusion rules (negative evidence)
      6. Severity flagging
      7. Differential diagnosis support
      8. Full explanation generation
    """

    def __init__(self):
        self.rules       = MEDICAL_RULES
        self.chains      = RULE_CHAINS

        # Separate rules by category
        self.diagnostic_rules = [r for r in self.rules if r["category"] == "diagnostic"]
        self.exclusion_rules  = [r for r in self.rules if r["category"] == "exclusion"]
        self.severity_rules   = [r for r in self.rules if r["category"] == "severity"]

    # ────────────────────────────────────────────────────────
    # CORE: Evaluate all rules
    # ────────────────────────────────────────────────────────
    def evaluate(
        self,
        symptoms: List[str],
        min_coverage: float = 0.5
    ) -> List[Dict]:
        """
        Evaluate all diagnostic rules against symptoms.

        A rule fires when ≥ min_coverage of its conditions match.
        Results sorted by: coverage DESC, then confidence DESC.

        Args:
            symptoms:     Patient symptom list
            min_coverage: Minimum fraction of conditions required

        Returns:
            List of triggered rules with match details
        """
        symptom_set  = set(symptoms)
        triggered    = []

        for rule in self.diagnostic_rules:
            conditions     = rule["conditions"]
            matched        = [c for c in conditions if c in symptom_set]
            coverage       = len(matched) / len(conditions)

            if coverage >= min_coverage:
                triggered.append({
                    "rule_id":     rule["rule_id"],
                    "category":    rule["category"],
                    "conditions":  conditions,
                    "conclusion":  rule["conclusion"],
                    "confidence":  rule["confidence"],
                    "weight":      rule["weight"],
                    "matched":     matched,
                    "coverage":    round(coverage, 3),
                    "match_label": f"{len(matched)}/{len(conditions)} conditions met",
                    "description": rule["description"],
                    "severity":    rule["severity"],
                    "excludes":    rule.get("excludes", []),
                })

        triggered.sort(
            key=lambda r: (r["coverage"], r["confidence"]),
            reverse=True
        )
        return triggered

    # ────────────────────────────────────────────────────────
    # SCORING: Confidence score per disease
    # ────────────────────────────────────────────────────────
    def score_diseases(
        self,
        symptoms: List[str],
        bayesian_results: Optional[List[Dict]] = None
    ) -> Dict[str, Dict]:
        """
        Compute a composite rule-based score for each disease.

        Score formula:
          score(D) = Σ (confidence × weight × coverage) for all rules → D
                   + chain_boost(D)
                   - exclusion_penalty(D)

        Args:
            symptoms:         Patient symptoms
            bayesian_results: Optional Bayesian results to blend with

        Returns:
            Dict of {disease: {score, rules_fired, chain_boosts, ...}}
        """
        triggered       = self.evaluate(symptoms, min_coverage=0.5)
        fired_rule_ids  = {r["rule_id"] for r in triggered}

        # Base scores from triggered rules
        disease_scores = {}
        for rule in triggered:
            d = rule["conclusion"]
            if d not in disease_scores:
                disease_scores[d] = {
                    "score":       0.0,
                    "rules_fired": [],
                    "chain_boost": 0.0,
                    "excluded_by": [],
                    "raw_score":   0.0
                }
            contribution = rule["confidence"] * rule["weight"] * rule["coverage"]
            disease_scores[d]["score"]       += contribution
            disease_scores[d]["raw_score"]   += contribution
            disease_scores[d]["rules_fired"].append(rule["rule_id"])

        # Apply rule chain boosts
        chain_boosts = self._evaluate_chains(fired_rule_ids)
        for boost in chain_boosts:
            d = boost["boost_disease"]
            if d in disease_scores:
                disease_scores[d]["score"]       += boost["boost_amount"]
                disease_scores[d]["chain_boost"] += boost["boost_amount"]

        # Apply exclusion penalties
        exclusions = self._evaluate_exclusions(symptoms)
        for exc in exclusions:
            for d in exc["excludes"]:
                if d in disease_scores:
                    disease_scores[d]["score"]       -= 0.2
                    disease_scores[d]["excluded_by"].append(exc["rule_id"])

        # Normalize scores to 0–1
        if disease_scores:
            max_score = max(v["score"] for v in disease_scores.values())
            if max_score > 0:
                for d in disease_scores:
                    disease_scores[d]["normalized"] = round(
                        disease_scores[d]["score"] / max_score, 3
                    )

        return disease_scores

    # ────────────────────────────────────────────────────────
    # CHAINS: Rule chaining boosts
    # ────────────────────────────────────────────────────────
    def _evaluate_chains(self, fired_ids: Set[str]) -> List[Dict]:
        """Check which rule chains are activated"""
        active_chains = []
        for chain in self.chains:
            if all(r in fired_ids for r in chain["required_rules"]):
                active_chains.append(chain)
        return active_chains

    # ────────────────────────────────────────────────────────
    # EXCLUSIONS: Negative evidence rules
    # ────────────────────────────────────────────────────────
    def _evaluate_exclusions(self, symptoms: List[str]) -> List[Dict]:
        """Evaluate exclusion rules (negative evidence)"""
        symptom_set = set(symptoms)
        exclusions  = []
        for rule in self.exclusion_rules:
            matched = [c for c in rule["conditions"] if c in symptom_set]
            if len(matched) == len(rule["conditions"]):
                exclusions.append({
                    "rule_id":     rule["rule_id"],
                    "excludes":    rule["excludes"],
                    "description": rule["description"],
                    "triggered_by":matched
                })
        return exclusions

    # ────────────────────────────────────────────────────────
    # SEVERITY: Check for urgent symptoms
    # ────────────────────────────────────────────────────────
    def check_severity(self, symptoms: List[str]) -> List[Dict]:
        """
        Check if any severity rules trigger.
        Returns urgency flags with descriptions.
        """
        symptom_set = set(symptoms)
        alerts      = []
        for rule in self.severity_rules:
            matched  = [c for c in rule["conditions"] if c in symptom_set]
            coverage = len(matched) / len(rule["conditions"])
            if coverage >= 0.67:
                alerts.append({
                    "rule_id":     rule["rule_id"],
                    "conclusion":  rule["conclusion"],
                    "description": rule["description"],
                    "severity":    rule["severity"],
                    "matched":     matched,
                    "coverage":    round(coverage, 3)
                })
        return alerts

    # ────────────────────────────────────────────────────────
    # CONTRADICTIONS: Detect conflicting disease signals
    # ────────────────────────────────────────────────────────
    def detect_contradictions(self, symptoms: List[str]) -> List[Dict]:
        """
        Detect when rules suggest contradictory diseases.

        Example contradiction:
          Rules fire for both Asthma (no fever expected)
          AND Influenza (fever expected) simultaneously.
        """
        triggered   = self.evaluate(symptoms)
        conclusions = [r["conclusion"] for r in triggered if r["coverage"] >= 0.67]

        contradictions = []

        # Known conflicting pairs
        conflict_pairs = [
            ("Asthma",      "Influenza",  "Asthma rarely presents with fever; Influenza always does"),
            ("Common Cold", "Pneumonia",  "Common Cold is mild; Pneumonia involves lower respiratory tract"),
            ("Asthma",      "COVID-19",   "Asthma: no fever; COVID-19: fever typically present"),
        ]

        for d1, d2, reason in conflict_pairs:
            if d1 in conclusions and d2 in conclusions:
                contradictions.append({
                    "disease_1":  d1,
                    "disease_2":  d2,
                    "reason":     reason,
                    "resolution": f"Consider additional tests to differentiate {d1} from {d2}"
                })

        return contradictions

    # ────────────────────────────────────────────────────────
    # DIFFERENTIAL: Ranked differential diagnosis
    # ────────────────────────────────────────────────────────
    def differential_diagnosis(self, symptoms: List[str]) -> List[Dict]:
        """
        Generate a ranked differential diagnosis list
        based on rule evidence strength.
        """
        scores = self.score_diseases(symptoms)

        if not scores:
            return []

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )

        return [
            {
                "rank":        i + 1,
                "disease":     disease,
                "score":       round(data["score"], 3),
                "normalized":  data.get("normalized", 0),
                "rules_fired": data["rules_fired"],
                "chain_boost": round(data["chain_boost"], 3),
                "likelihood":  (
                    "High"   if data.get("normalized", 0) > 0.75 else
                    "Medium" if data.get("normalized", 0) > 0.40 else
                    "Low"
                )
            }
            for i, (disease, data) in enumerate(ranked)
        ]

    # ────────────────────────────────────────────────────────
    # EXPLANATION: Human-readable output
    # ────────────────────────────────────────────────────────
    def explain_rule(self, rule: Dict) -> str:
        """Generate a human-readable explanation for one rule"""
        matched_str = " ∧ ".join(rule["matched"])
        missing     = [c for c in rule["conditions"] if c not in rule["matched"]]
        missing_str = f"  Missing: {', '.join(missing)}" if missing else "  All conditions met!"

        return (
            f"Rule {rule['rule_id']} [{rule['category'].upper()}]: "
            f"{matched_str} → {rule['conclusion']}\n"
            f"  {rule['match_label']} ({rule['coverage']*100:.0f}% match) | "
            f"Confidence: {rule['confidence']*100:.0f}% | Weight: {rule['weight']}\n"
            f"  {missing_str}\n"
            f"  Reason: {rule['description']}"
        )

    def generate_full_explanation(self, symptoms: List[str]) -> Dict:
        """
        Generate a complete diagnostic explanation including:
          - Triggered rules
          - Rule chain activations
          - Exclusion flags
          - Severity alerts
          - Contradictions
          - Differential diagnosis
        """
        triggered     = self.evaluate(symptoms)
        fired_ids     = {r["rule_id"] for r in triggered}
        chains        = self._evaluate_chains(fired_ids)
        exclusions    = self._evaluate_exclusions(symptoms)
        severity      = self.check_severity(symptoms)
        contradictions= self.detect_contradictions(symptoms)
        differential  = self.differential_diagnosis(symptoms)

        return {
            "symptoms_analyzed": symptoms,
            "rules_triggered":   len(triggered),
            "triggered_rules":   triggered[:8],
            "chain_activations": chains,
            "exclusion_flags":   exclusions,
            "severity_alerts":   severity,
            "contradictions":    contradictions,
            "differential":      differential,
            "summary":           self._build_summary(triggered, chains, severity, differential)
        }

    def _build_summary(
        self,
        triggered:    List[Dict],
        chains:       List[Dict],
        severity:     List[Dict],
        differential: List[Dict]
    ) -> str:
        """Build a plain-English summary of the rule analysis"""
        lines = []

        if not triggered:
            return "No diagnostic rules triggered. Insufficient symptom information."

        # Top disease
        if differential:
            top = differential[0]
            lines.append(
                f"Logic engine points to {top['disease']} as most likely "
                f"(score: {top['score']:.2f}, {len(top['rules_fired'])} rule(s) fired)."
            )

        # Chain activations
        if chains:
            for chain in chains:
                lines.append(
                    f"Rule chain {chain['chain_id']} activated: "
                    f"{chain['description']}"
                )

        # Severity alerts
        if severity:
            for alert in severity:
                lines.append(f"⚠️ {alert['description']}")

        # Total rules
        lines.append(
            f"Total: {len(triggered)} rule(s) triggered across "
            f"{len(set(r['conclusion'] for r in triggered))} disease(s)."
        )

        return " | ".join(lines)

    def get_rule_conclusions(self, symptoms: List[str]) -> List[str]:
        """Returns deduplicated list of diseases suggested by rules"""
        triggered = self.evaluate(symptoms)
        return list(dict.fromkeys([r["conclusion"] for r in triggered]))

    def get_all_rules_summary(self) -> List[Dict]:
        """Returns all rules for the /rules API endpoint"""
        return [
            {
                "rule_id":     r["rule_id"],
                "category":    r["category"],
                "conditions":  r["conditions"],
                "conclusion":  r["conclusion"],
                "confidence":  r["confidence"],
                "description": r["description"],
                "severity":    r["severity"]
            }
            for r in self.rules
        ]

    def get_stats(self) -> Dict:
        """Returns statistics about the rule base"""
        diseases = list(set(r["conclusion"] for r in self.diagnostic_rules))
        return {
            "total_rules":      len(self.rules),
            "diagnostic_rules": len(self.diagnostic_rules),
            "exclusion_rules":  len(self.exclusion_rules),
            "severity_rules":   len(self.severity_rules),
            "rule_chains":      len(self.chains),
            "diseases_covered": len(diseases),
            "avg_confidence":   round(
                sum(r["confidence"] for r in self.diagnostic_rules)
                / len(self.diagnostic_rules), 3
            )
        }


# ============================================================
# Module-level singleton
# ============================================================
rule_engine = RuleEngine()


# ============================================================
# Standalone test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("RespiraSense AI — Phase 8: Logic Rule Engine")
    print("=" * 60)

    # ── Test 1: COVID-19 signature
    print("\nTest 1 — COVID-19 Symptoms")
    print("-" * 50)
    s1 = ["Fever", "Cough", "Loss of Smell", "Fatigue"]
    result = rule_engine.generate_full_explanation(s1)

    print(f"  Symptoms : {s1}")
    print(f"  Rules triggered: {result['rules_triggered']}")
    print(f"\n  Differential Diagnosis:")
    for d in result["differential"]:
        bar = "█" * int(d["normalized"] * 20)
        print(f"    {d['rank']}. {d['disease']:<15} score={d['score']:.2f} "
              f"likelihood={d['likelihood']:<7}  {bar}")

    if result["chain_activations"]:
        print(f"\n  🔗 Chain Activations:")
        for c in result["chain_activations"]:
            print(f"    {c['chain_id']}: {c['description']}")

    print(f"\n  Summary: {result['summary']}")

    # ── Test 2: Pneumonia
    print("\n\nTest 2 — Pneumonia Symptoms")
    print("-" * 50)
    s2 = ["Fever", "Cough", "Shortness of Breath", "Chest Pain"]
    result2 = rule_engine.generate_full_explanation(s2)
    print(f"  Symptoms : {s2}")
    for d in result2["differential"][:3]:
        print(f"    {d['rank']}. {d['disease']:<15} score={d['score']:.2f}  {d['likelihood']}")
    if result2["severity_alerts"]:
        for alert in result2["severity_alerts"]:
            print(f"  {alert['description']}")

    # ── Test 3: Asthma vs Influenza contradiction
    print("\n\nTest 3 — Contradiction Detection")
    print("-" * 50)
    s3 = ["Wheezing", "Cough", "Fever", "Sore Throat", "Shortness of Breath"]
    result3 = rule_engine.generate_full_explanation(s3)
    print(f"  Symptoms: {s3}")
    if result3["contradictions"]:
        print(f"  ⚡ Contradictions detected:")
        for c in result3["contradictions"]:
            print(f"    {c['disease_1']} vs {c['disease_2']}: {c['reason']}")
    else:
        print("  No contradictions detected")

    # ── Test 4: Exclusion rules
    print("\n\nTest 4 — Exclusion Rules")
    print("-" * 50)
    s4 = ["Runny Nose", "Cough", "Loss of Smell"]
    result4 = rule_engine.generate_full_explanation(s4)
    print(f"  Symptoms: {s4}")
    if result4["exclusion_flags"]:
        print(f"  🚫 Exclusion flags:")
        for e in result4["exclusion_flags"]:
            print(f"    Rule {e['rule_id']}: {e['description']}")

    # ── Test 5: Rule base stats
    print("\n\nTest 5 — Rule Base Statistics")
    print("-" * 50)
    stats = rule_engine.get_stats()
    for k, v in stats.items():
        print(f"  {k:<25} {v}")

    print("\n✅ Phase 8 Logic Rule Engine complete!")
