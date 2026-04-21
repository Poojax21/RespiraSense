# ============================================================
# ai_engine/explainability/xai_module.py — Phase 9
# ============================================================
# EXPLAINABLE AI MODULE — Full XAI Implementation
#
# TECHNIQUES IMPLEMENTED:
#
#   1. Ablation-based Feature Importance (Leave-One-Out)
#      influence(Si) = P(D|S) - P(D|S minus {Si})
#
#   2. SHAP-style Marginal Contribution
#      Computes average marginal contribution across all
#      possible symptom subsets (approximated via sampling)
#
#   3. Multi-Disease Comparison
#      Shows how each symptom shifts probabilities across
#      ALL diseases simultaneously
#
#   4. Counterfactual Reasoning
#      "What if symptom X was absent/added?"
#
#   5. Confidence Intervals
#      Bootstrap-style uncertainty estimates
#
#   6. Natural Language Report Generation
#      Human-readable clinical explanation
#
#   7. Evidence Weight (Likelihood Ratio)
#      LR(Sᵢ) = P(Sᵢ|D) / P(Sᵢ|¬D)
#
# HOW TO RUN:
#   python ai_engine/explainability/xai_module.py
# ============================================================

import sys
import os

# Ensure project root is in path (allows running this file directly)
_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np
from typing import List, Dict, Optional, Tuple
from itertools import combinations

from ai_engine.bayesian_model.bayesian_engine import (
    bayesian_engine, SYMPTOMS, DISEASES, CPT, PRIORS
)


# ============================================================
# LIKELIHOOD RATIO TABLE
# LR > 1  → symptom increases disease probability
# LR > 10 → very strong evidence for disease
# LR < 1  → symptom decreases disease probability
# ============================================================
def _compute_likelihood_ratios() -> Dict[str, Dict[str, float]]:
    """
    Compute Likelihood Ratio for each symptom-disease pair.
    LR(S|D) = P(S|D) / P(S|¬D)

    LR interpretation:
      > 10   : Strong positive evidence
      2 – 10 : Moderate positive evidence
      0.5–2  : Minimal evidence
      < 0.5  : Moderate negative evidence (rules out)
      < 0.1  : Strong negative evidence
    """
    lr_table = {}
    n_diseases = len(DISEASES)

    for i, disease in enumerate(DISEASES):
        lr_table[disease] = {}
        prior = PRIORS[disease]

        for j, symptom in enumerate(SYMPTOMS):
            p_s_given_d     = CPT[i][j]

            # P(S | ¬D) = weighted average across all other diseases
            other_probs = []
            other_priors = []
            for k, other_disease in enumerate(DISEASES):
                if k != i:
                    other_probs.append(CPT[k][j])
                    other_priors.append(PRIORS[other_disease])

            # Normalize other priors
            total_other = sum(other_priors)
            p_s_given_not_d = sum(
                p * w / total_other
                for p, w in zip(other_probs, other_priors)
            )

            # Likelihood ratio
            if p_s_given_not_d > 0:
                lr = p_s_given_d / p_s_given_not_d
            else:
                lr = float('inf')

            lr_table[disease][symptom] = round(lr, 3)

    return lr_table


LR_TABLE = _compute_likelihood_ratios()


class XAIModule:
    """
    Full Explainable AI Module — Phase 9

    Implements multiple XAI techniques to explain why the
    Bayesian model predicted a particular disease.
    """

    def __init__(self):
        self.engine = bayesian_engine

    # ─────────────────────────────────────────────────────────
    # 1. LEAVE-ONE-OUT INFLUENCE (core method)
    # ─────────────────────────────────────────────────────────
    def symptom_influence(
        self,
        symptoms: List[str],
        target_disease: str
    ) -> List[Dict]:
        """
        Ablation-based feature importance.
        For each symptom: how much does removing it change P(disease)?

        influence(Si) = P(D | S_all) - P(D | S_all minus Si)

        Returns symptoms sorted by absolute impact (most important first).
        """
        if not symptoms:
            return []

        base_probs = self.engine.infer(symptoms)
        base_prob  = base_probs.get(target_disease, 0.0)

        influences = []
        for symptom in symptoms:
            without       = [s for s in symptoms if s != symptom]
            probs_without = self.engine.infer(without) if without else \
                            {d: PRIORS[d] for d in DISEASES}
            prob_without  = probs_without.get(target_disease, 0.0)

            impact     = base_prob - prob_without
            impact_pct = f"{'+' if impact >= 0 else ''}{impact * 100:.1f}%"

            # Get likelihood ratio for this symptom-disease pair
            sym_key = symptom.replace(" ", "_")
            lr      = LR_TABLE.get(target_disease, {}).get(sym_key, 1.0)

            # Evidence strength label
            strength = (
                "Very Strong" if abs(impact) > 0.15 else
                "Strong"      if abs(impact) > 0.08 else
                "Moderate"    if abs(impact) > 0.03 else
                "Weak"
            )

            influences.append({
                "symptom":          symptom,
                "impact":           round(impact, 4),
                "impact_pct":       impact_pct,
                "base_prob":        round(base_prob, 4),
                "prob_without":     round(prob_without, 4),
                "likelihood_ratio": lr,
                "strength":         strength,
                "direction":        "increases" if impact > 0 else "decreases"
            })

        influences.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return influences

    # ─────────────────────────────────────────────────────────
    # 1.5 COMPREHENSIVE SIMULATION (all symptoms)
    # ─────────────────────────────────────────────────────────
    def comprehensive_simulation(
        self,
        symptoms: List[str],
        target_disease: str
    ) -> List[Dict]:
        """
        Calculates simulation impact for ALL supported symptoms.
        - If symptom is present: impact of REMOVAL (LOO).
        - If symptom is absent: impact of ADDITION.
        
        Returns results sorted by absolute impact.
        """
        base_probs = self.engine.infer(symptoms)
        base_prob  = base_probs.get(target_disease, 0.0)
        
        simulations = []
        for symptom in SYMPTOMS:
            if symptom in symptoms:
                # Symptom is present, what if we remove it?
                without       = [s for s in symptoms if s != symptom]
                probs_without = self.engine.infer(without) if without else \
                                {d: PRIORS[d] for d in DISEASES}
                prob_alt      = probs_without.get(target_disease, 0.0)
                # impact = current - without (how much it contributes NOW)
                impact        = base_prob - prob_alt
                mode          = "present"
            else:
                # Symptom is absent, what if we add it?
                with_extra    = symptoms + [symptom]
                probs_with    = self.engine.infer(with_extra)
                prob_alt      = probs_with.get(target_disease, 0.0)
                # impact = with - current (how much it WOULD contribute)
                impact        = prob_alt - base_prob
                mode          = "absent"

            impact_pct = f"{'+' if impact >= 0 else ''}{impact * 100:.1f}%"
            
            # Strength label
            strength = (
                "Very Strong" if abs(impact) > 0.15 else
                "Strong"      if abs(impact) > 0.08 else
                "Moderate"    if abs(impact) > 0.03 else
                "Weak"
            )

            simulations.append({
                "symptom":    symptom,
                "impact":     round(impact, 4),
                "impact_pct": impact_pct,
                "strength":   strength,
                "mode":       mode,
                "is_present": symptom in symptoms
            })

        simulations.sort(key=lambda x: abs(x["impact"]), reverse=True)
        return simulations

    # ─────────────────────────────────────────────────────────
    # 2. SHAP-STYLE MARGINAL CONTRIBUTIONS
    # ─────────────────────────────────────────────────────────
    def shap_values(
        self,
        symptoms: List[str],
        target_disease: str,
        max_samples: int = 50
    ) -> List[Dict]:
        """
        Approximate SHAP (SHapley Additive exPlanations) values.

        SHAP = average marginal contribution across all
               possible orderings/subsets of symptoms.

        phi(Si) = avg marginal contribution across all subsets

        We approximate this by sampling random subsets.

        Returns:
            SHAP values per symptom for target_disease
        """
        if not symptoms or len(symptoms) < 2:
            return self.symptom_influence(symptoms, target_disease)

        n         = len(symptoms)
        shap_vals = {s: [] for s in symptoms}

        # Sample random subsets
        np.random.seed(42)  # Reproducible
        for _ in range(min(max_samples, 2**n)):
            # Random subset size
            subset_size = np.random.randint(0, n)
            indices     = np.random.choice(n, subset_size, replace=False)
            subset      = [symptoms[i] for i in indices]

            for symptom in symptoms:
                if symptom in subset:
                    continue

                # Marginal contribution of this symptom
                with_symptom    = subset + [symptom]
                prob_with       = self.engine.infer(with_symptom).get(target_disease, 0.0)
                prob_without    = self.engine.infer(subset).get(target_disease, 0.0) \
                                  if subset else PRIORS.get(target_disease, 0.1)
                marginal        = prob_with - prob_without
                shap_vals[symptom].append(marginal)

        # Average marginal contributions
        results = []
        for symptom in symptoms:
            vals     = shap_vals[symptom]
            shap_val = float(np.mean(vals)) if vals else 0.0
            std_val  = float(np.std(vals))  if vals else 0.0

            results.append({
                "symptom":      symptom,
                "shap_value":   round(shap_val, 4),
                "shap_pct":     f"{'+' if shap_val >= 0 else ''}{shap_val*100:.1f}%",
                "std":          round(std_val, 4),
                "ci_lower":     round(shap_val - 1.96 * std_val, 4),
                "ci_upper":     round(shap_val + 1.96 * std_val, 4),
                "n_samples":    len(vals)
            })

        results.sort(key=lambda x: abs(x["shap_value"]), reverse=True)
        return results

    # ─────────────────────────────────────────────────────────
    # 3. MULTI-DISEASE COMPARISON
    # ─────────────────────────────────────────────────────────
    def multi_disease_influence(
        self,
        symptoms: List[str]
    ) -> Dict[str, List[Dict]]:
        """
        Compute symptom influences across ALL diseases simultaneously.

        Returns a dict: {disease: [influences]} for every disease.
        Useful for showing how the same symptom affects different diseases.
        """
        all_probs  = self.engine.infer(symptoms)
        result     = {}

        for disease in DISEASES:
            influences = []
            base_prob  = all_probs.get(disease, 0.0)

            for symptom in symptoms:
                without      = [s for s in symptoms if s != symptom]
                prob_without = self.engine.infer(without).get(disease, 0.0) \
                               if without else PRIORS.get(disease, 0.0)
                impact       = base_prob - prob_without

                influences.append({
                    "symptom":   symptom,
                    "impact":    round(impact, 4),
                    "impact_pct":f"{'+' if impact >= 0 else ''}{impact*100:.1f}%"
                })

            influences.sort(key=lambda x: abs(x["impact"]), reverse=True)
            result[disease] = {
                "probability": round(base_prob, 4),
                "percentage":  f"{base_prob*100:.1f}%",
                "influences":  influences
            }

        return result

    # ─────────────────────────────────────────────────────────
    # 4. COUNTERFACTUAL REASONING
    # ─────────────────────────────────────────────────────────
    def counterfactual(
        self,
        symptoms: List[str],
        remove_symptom: str,
        target_disease: str
    ) -> Dict:
        """
        What-If Analysis: What would happen if a symptom was absent?

        Also computes what the NEW top disease would be
        after removing the symptom.
        """
        probs_with    = self.engine.infer(symptoms)
        prob_with     = probs_with.get(target_disease, 0.0)

        without       = [s for s in symptoms if s != remove_symptom]
        probs_without = self.engine.infer(without) if without else \
                        {d: PRIORS[d] for d in DISEASES}
        prob_without  = probs_without.get(target_disease, 0.0)

        delta         = prob_without - prob_with
        delta_pct     = f"{'+' if delta >= 0 else ''}{delta*100:.1f}%"

        # New top disease after removal
        new_top       = max(probs_without.items(), key=lambda x: x[1])

        # Interpretation
        if abs(delta) < 0.01:
            interp = f"Removing {remove_symptom} has minimal effect on {target_disease} probability."
        elif delta < 0:
            interp = (
                f"Removing '{remove_symptom}' would drop {target_disease} probability "
                f"from {prob_with*100:.1f}% → {prob_without*100:.1f}% "
                f"(−{abs(delta)*100:.1f}%). "
                f"This symptom is a KEY indicator of {target_disease}."
            )
        else:
            interp = (
                f"Removing '{remove_symptom}' would raise {target_disease} probability "
                f"from {prob_with*100:.1f}% → {prob_without*100:.1f}% "
                f"(+{delta*100:.1f}%). "
                f"This symptom actually works AGAINST {target_disease}."
            )

        return {
            "symptom_removed":     remove_symptom,
            "target_disease":      target_disease,
            "probability_with":    round(prob_with, 4),
            "probability_without": round(prob_without, 4),
            "delta":               round(delta, 4),
            "delta_pct":           delta_pct,
            "new_top_disease":     new_top[0],
            "new_top_probability": round(new_top[1], 4),
            "interpretation":      interp,
            "symptoms_remaining":  without
        }

    def counterfactual_add(
        self,
        symptoms: List[str],
        add_symptom: str,
        target_disease: str
    ) -> Dict:
        """
        What-If: What if an ADDITIONAL symptom was present?
        """
        if add_symptom in symptoms:
            return {"error": f"'{add_symptom}' is already in the symptom list"}

        probs_without = self.engine.infer(symptoms)
        prob_without  = probs_without.get(target_disease, 0.0)

        with_extra    = symptoms + [add_symptom]
        probs_with    = self.engine.infer(with_extra)
        prob_with     = probs_with.get(target_disease, 0.0)

        delta     = prob_with - prob_without
        delta_pct = f"{'+' if delta >= 0 else ''}{delta*100:.1f}%"

        return {
            "symptom_added":       add_symptom,
            "target_disease":      target_disease,
            "probability_without": round(prob_without, 4),
            "probability_with":    round(prob_with, 4),
            "delta":               round(delta, 4),
            "delta_pct":           delta_pct,
            "interpretation": (
                f"Adding '{add_symptom}' would {'increase' if delta > 0 else 'decrease'} "
                f"{target_disease} probability by {abs(delta)*100:.1f}% "
                f"({prob_without*100:.1f}% → {prob_with*100:.1f}%)."
            )
        }

    # ─────────────────────────────────────────────────────────
    # 5. EVIDENCE WEIGHT (Likelihood Ratios)
    # ─────────────────────────────────────────────────────────
    def evidence_weights(
        self,
        symptoms: List[str],
        target_disease: str
    ) -> List[Dict]:
        """
        Compute Likelihood Ratio for each symptom.

        LR(S|D) = P(S|D) / P(S|¬D)

        LR interpretation:
          > 10   → Very strong evidence FOR disease
          2–10   → Moderate evidence for disease
          1      → Symptom has no discriminating power
          0.1–0.5→ Moderate evidence AGAINST disease
          < 0.1  → Strong evidence against disease
        """
        weights = []
        for symptom in symptoms:
            sym_key = symptom.replace(" ", "_")
            lr      = LR_TABLE.get(target_disease, {}).get(sym_key, 1.0)
            log_lr  = float(np.log10(lr)) if lr > 0 else -3.0

            weights.append({
                "symptom":         symptom,
                "likelihood_ratio":lr,
                "log_lr":          round(log_lr, 3),
                "interpretation": (
                    "Very strong evidence FOR"   if lr > 10  else
                    "Moderate evidence for"      if lr > 2   else
                    "Minimal evidence"           if lr > 0.5 else
                    "Moderate evidence AGAINST"  if lr > 0.1 else
                    "Strong evidence AGAINST"
                )
            })

        weights.sort(key=lambda x: x["likelihood_ratio"], reverse=True)
        return weights

    # ─────────────────────────────────────────────────────────
    # 6. DIAGNOSTIC PATHWAY
    # ─────────────────────────────────────────────────────────
    def diagnostic_pathway(
        self,
        symptoms: List[str],
        target_disease: str
    ) -> Dict:
        """
        Shows step-by-step how the probability builds up
        as each symptom is added one by one.

        Reveals WHICH symptom had the biggest jump.
        """
        # Sort symptoms by individual evidence strength
        ranked_syms = []
        for s in symptoms:
            lr  = LR_TABLE.get(target_disease, {}).get(s.replace(" ", "_"), 1.0)
            ranked_syms.append((s, lr))
        ranked_syms.sort(key=lambda x: x[1], reverse=True)
        ordered_symptoms = [s for s, _ in ranked_syms]

        # Build probability step by step
        pathway  = []
        current  = []
        prev_prob = PRIORS.get(target_disease, 0.1)

        pathway.append({
            "step":        0,
            "symptom":     "Prior (no symptoms)",
            "symptoms_so_far": [],
            "probability": round(prev_prob, 4),
            "percentage":  f"{prev_prob*100:.1f}%",
            "delta":       0.0,
            "delta_pct":   "+0.0%"
        })

        for i, symptom in enumerate(ordered_symptoms):
            current.append(symptom)
            probs     = self.engine.infer(current)
            prob      = probs.get(target_disease, 0.0)
            delta     = prob - prev_prob
            delta_pct = f"{'+' if delta >= 0 else ''}{delta*100:.1f}%"

            pathway.append({
                "step":            i + 1,
                "symptom":         symptom,
                "symptoms_so_far": list(current),
                "probability":     round(prob, 4),
                "percentage":      f"{prob*100:.1f}%",
                "delta":           round(delta, 4),
                "delta_pct":       delta_pct,
                "cumulative_gain": round(prob - prev_prob, 4)
            })
            prev_prob = prob

        # Find biggest jump
        biggest_jump = max(pathway[1:], key=lambda x: x["delta"]) if len(pathway) > 1 else None

        return {
            "target_disease":  target_disease,
            "final_probability": pathway[-1]["probability"] if pathway else 0,
            "pathway":         pathway,
            "biggest_jump":    biggest_jump,
            "key_symptom":     biggest_jump["symptom"] if biggest_jump else None
        }

    # ─────────────────────────────────────────────────────────
    # 7. NATURAL LANGUAGE REPORT
    # ─────────────────────────────────────────────────────────
    def generate_clinical_report(
        self,
        symptoms: List[str],
        top_disease: str,
        top_prob: float,
        all_results: List[Dict],
        triggered_rules: List[Dict]
    ) -> str:
        """
        Generate a complete natural language clinical report.
        Explains the AI's reasoning in plain English.
        """
        influences = self.symptom_influence(symptoms, top_disease)
        ev_weights = self.evidence_weights(symptoms, top_disease)
        pathway    = self.diagnostic_pathway(symptoms, top_disease)

        lines = []

        # ── Header
        lines.append(f"CLINICAL AI REPORT — RespiraSense")
        lines.append(f"{'─' * 45}")

        # ── Primary diagnosis
        confidence_label = (
            "High confidence"   if top_prob > 0.5 else
            "Moderate confidence" if top_prob > 0.3 else
            "Low confidence"
        )
        lines.append(
            f"\nPRIMARY DIAGNOSIS: {top_disease} ({top_prob*100:.1f}%)"
        )
        lines.append(f"Confidence level: {confidence_label}")

        # ── Symptoms summary
        lines.append(f"\nSYMPTOMS ANALYZED ({len(symptoms)}):")
        lines.append(f"  {', '.join(symptoms)}")

        # ── Key drivers
        positive = [i for i in influences if i["impact"] > 0]
        negative = [i for i in influences if i["impact"] < 0]

        if positive:
            lines.append(f"\nKEY DRIVERS (symptoms supporting {top_disease}):")
            for inf in positive[:3]:
                lines.append(
                    f"  • {inf['symptom']:<22} contributes {inf['impact_pct']} "
                    f"[{inf['strength']}]"
                )

        if negative:
            lines.append(f"\nCOUNTER-EVIDENCE (symptoms against {top_disease}):")
            for inf in negative[:2]:
                lines.append(
                    f"  • {inf['symptom']:<22} contributes {inf['impact_pct']} "
                    f"[{inf['strength']}]"
                )

        # ── Evidence weights
        strong_ev = [e for e in ev_weights if e["likelihood_ratio"] > 2]
        if strong_ev:
            lines.append(f"\nLIKELIHOOD RATIOS (top discriminating symptoms):")
            for e in strong_ev[:3]:
                lines.append(
                    f"  • {e['symptom']:<22} LR = {e['likelihood_ratio']:.2f} "
                    f"— {e['interpretation']}"
                )

        # ── Diagnostic pathway
        if pathway["key_symptom"]:
            lines.append(
                f"\nKEY FINDING: '{pathway['key_symptom']}' produced the "
                f"largest probability jump ({pathway['biggest_jump']['delta_pct']})"
            )

        # ── Rule evidence
        if triggered_rules:
            lines.append(f"\nLOGIC RULES TRIGGERED ({len(triggered_rules)}):")
            for rule in triggered_rules[:3]:
                matched = " ∧ ".join(rule["matched"])
                lines.append(
                    f"  • {matched} → {rule['conclusion']} "
                    f"(confidence: {rule['confidence']*100:.0f}%, "
                    f"match: {rule['coverage']*100:.0f}%)"
                )

        # ── Differential
        lines.append(f"\nDIFFERENTIAL DIAGNOSIS:")
        for r in all_results[:4]:
            bar = "█" * int(r["probability"] * 20)
            lines.append(
                f"  {r['disease']:<18} {r['percentage']:>7}  {bar}"
            )

        # ── Disclaimer
        lines.append(f"\n{'─' * 45}")
        lines.append(
            "⚠️  This is an AI-assisted analysis only. "
            "Always consult a qualified medical professional."
        )

        return "\n".join(lines)

    # ─────────────────────────────────────────────────────────
    # 8. FULL EXPLANATION (for API response)
    # ─────────────────────────────────────────────────────────
    def generate_explanation(
        self,
        symptoms: List[str],
        top_disease: str,
        top_prob: float,
        triggered_rules: List[Dict]
    ) -> Dict:
        """
        Generate complete structured explanation for the API.
        Combines all XAI techniques into one response.
        """
        influences  = self.symptom_influence(symptoms, top_disease)
        shap_vals   = self.shap_values(symptoms, top_disease)
        ev_weights  = self.evidence_weights(symptoms, top_disease)
        pathway     = self.diagnostic_pathway(symptoms, top_disease)

        # Natural language summary
        positive_syms = [i["symptom"] for i in influences if i["impact"] > 0][:3]
        pos_str = ", ".join(positive_syms) if positive_syms else "the symptoms provided"

        key_sym   = pathway.get("key_symptom", positive_syms[0] if positive_syms else "")
        key_jump  = pathway.get("biggest_jump", {})
        jump_str  = key_jump.get("delta_pct", "") if key_jump else ""

        summary = (
            f"The AI predicts {top_disease} with {top_prob*100:.1f}% probability. "
            f"Most influential symptoms: {pos_str}. "
        )
        if key_sym and jump_str:
            summary += (
                f"'{key_sym}' was the single most impactful symptom ({jump_str} probability jump). "
            )
        if triggered_rules:
            r = triggered_rules[0]
            summary += (
                f"Logic rule confirmed: {' ∧ '.join(r['matched'])} → "
                f"{r['conclusion']} ({r['confidence']*100:.0f}% confidence)."
            )

        return {
            "top_disease":      top_disease,
            "top_probability":  round(top_prob, 4),
            "summary":          summary,
            "influences":       influences,
            "shap_values":      shap_vals,
            "evidence_weights": ev_weights,
            "pathway":          pathway["pathway"],
            "key_symptom":      key_sym,
            "triggered_rules":  triggered_rules,
            "symptoms_count":   len(symptoms),
        }


# ============================================================
# Module-level singleton
# ============================================================
xai_module = XAIModule()


# ============================================================
# Standalone test
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("RespiraSense AI — Phase 9: XAI Module")
    print("=" * 60)

    symptoms   = ["Fever", "Cough", "Loss of Smell", "Fatigue"]
    target     = "COVID-19"

    print(f"\nSymptoms : {symptoms}")
    print(f"Target   : {target}")

    # ── Test 1: Leave-One-Out Influence
    print("\n── Test 1: Leave-One-Out Influence ──")
    influences = xai_module.symptom_influence(symptoms, target)
    for inf in influences:
        bar = "█" * int(abs(inf["impact"]) * 150)
        sign = "+" if inf["impact"] > 0 else ""
        print(f"  {inf['symptom']:<22} {sign}{inf['impact']*100:>6.1f}%  {bar:<20}  [{inf['strength']}]")

    # ── Test 2: SHAP Values
    print("\n── Test 2: SHAP-style Values ──")
    shap = xai_module.shap_values(symptoms, target)
    for s in shap:
        bar = "█" * int(abs(s["shap_value"]) * 150)
        print(f"  {s['symptom']:<22} SHAP={s['shap_pct']:>7}  CI=[{s['ci_lower']*100:.1f}%, {s['ci_upper']*100:.1f}%]")

    # ── Test 3: Evidence Weights
    print("\n── Test 3: Likelihood Ratios ──")
    ev = xai_module.evidence_weights(symptoms, target)
    for e in ev:
        print(f"  {e['symptom']:<22} LR={e['likelihood_ratio']:>6.2f}  {e['interpretation']}")

    # ── Test 4: Diagnostic Pathway
    print("\n── Test 4: Diagnostic Pathway ──")
    path = xai_module.diagnostic_pathway(symptoms, target)
    for step in path["pathway"]:
        bar = "█" * int(step["probability"] * 30)
        print(f"  Step {step['step']}: +{step['symptom']:<22} → {step['percentage']:>6}  {bar}")
    print(f"  Key symptom: '{path['key_symptom']}'")

    # ── Test 5: Counterfactual
    print("\n── Test 5: Counterfactual (remove Loss of Smell) ──")
    cf = xai_module.counterfactual(symptoms, "Loss of Smell", target)
    print(f"  With Loss of Smell    : {cf['probability_with']*100:.1f}%")
    print(f"  Without Loss of Smell : {cf['probability_without']*100:.1f}%")
    print(f"  Change                : {cf['delta_pct']}")
    print(f"  New top disease       : {cf['new_top_disease']}")
    print(f"\n  {cf['interpretation']}")

    # ── Test 6: Add Symptom
    print("\n── Test 6: Counterfactual Add (add Shortness of Breath) ──")
    add = xai_module.counterfactual_add(symptoms, "Shortness of Breath", target)
    print(f"  Without SOB : {add['probability_without']*100:.1f}%")
    print(f"  With SOB    : {add['probability_with']*100:.1f}%")
    print(f"  {add['interpretation']}")

    # ── Test 7: Clinical Report
    print("\n── Test 7: Clinical Report ──")
    all_results = [
        {"disease": "COVID-19",    "probability": 0.446, "percentage": "44.6%"},
        {"disease": "Influenza",   "probability": 0.279, "percentage": "27.9%"},
        {"disease": "Common Cold", "probability": 0.190, "percentage": "19.0%"},
        {"disease": "Bronchitis",  "probability": 0.039, "percentage": "3.9%"},
    ]
    report = xai_module.generate_clinical_report(
        symptoms, target, 0.446, all_results, []
    )
    print(report)

    print("\n✅ Phase 9 XAI Module complete!")
