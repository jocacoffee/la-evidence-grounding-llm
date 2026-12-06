"""Step 18 - post-submission exploratory analyses (existing outputs only; part (A) extended to all LLMs for the camera-ready).

(A) Anchoring in clean contrasts (C3, C5 and C4 generated together in one server session: Qwen3.5-9B ablation
    session; Gemma-4-E4B and Qwen3-14B control2 sessions, added for the camera-ready):
      C3 -> C5 adds only the risk estimate M1 (same retrieved evidence);  C5 -> C4 adds only SHAP.
    Measures per prediction group (correct / missed at-risk / false alarm): proposes outreach, states high/low risk.
(B) Net benefit on ALL 100 main-sample students: treat "proposes outreach" and "states high risk" as a flag for
    at-risk (Fail/Withdrawn) and compute sensitivity / specificity per condition, versus the model's own flag
    (predicted risk >= 0.5). The sample is stratified by outcome (50 at-risk, 50 not), so sensitivity and
    specificity are estimated on 50 students each; prevalence-dependent metrics are not reported.
Paired exact McNemar tests between conditions (same students).
Outputs: results/anchoring_clean_contrast.csv, results/net_benefit.csv, results/net_benefit_tests.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_extract import action_cats, stated_band  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ev = pd.read_csv(ROOT / "data" / "student_evidence.csv").set_index("enrolment_id")
SETS = [("qwen3.5-9b", "main", ["C2_student_data", "C3_rag", "C4_shap_rag"]),
        ("qwen3.5-9b (ablation session)", "ablation", ["C3_rag", "C5_rag_risk", "C4_shap_rag"]),
        ("qwen3.5-9b (control session)", "control_qwen35", ["C6_full_evidence", "C7_random5"]),
        ("gemma-4-e4b", "gemma", ["C2_student_data", "C3_rag", "C4_shap_rag"]),
        ("gemma-4-e4b (control)", "control_gemma", ["C6_full_evidence"]),
        ("qwen3-14b", "qwen14b", ["C3_rag", "C4_shap_rag"]),
        ("qwen3-14b (control)", "control_qwen14b", ["C6_full_evidence"]),
        ("gemma-4-e4b (control2 session)", "control2_gemma", ["C3_rag", "C5_rag_risk", "C4_shap_rag", "C7_random5"]),
        ("qwen3-14b (control2 session)", "control2_qwen14b", ["C3_rag", "C5_rag_risk", "C4_shap_rag", "C7_random5"])]
CLEAN = ["ablation", "control2_gemma", "control2_qwen14b"]  # sets where C3, C5, C4 were generated in one session

rows = []
for llm, s, conds in SETS:
    for o in map(json.loads, open(R / f"llm_outputs_{s}.jsonl")):
        if o["condition"] not in conds:
            continue
        p = o["parsed"] or {}
        e = o["enrolment_id"]
        rows.append({"llm": llm, "set": s, "condition": o["condition"], "enrolment_id": e,
                     "outreach": "outreach" in action_cats(p), "assessment": "assessment" in action_cats(p),
                     "high": stated_band(p) == "high",
                     "low": stated_band(p) == "low", "true_at_risk": ev.loc[e, "true_final_result_NOT_FOR_LLM"] in
                     ("Fail", "Withdrawn"), "model_flag": ev.loc[e, "predicted_risk"] >= 0.5})
D = pd.DataFrame(rows)
D["group"] = np.select([D.model_flag == D.true_at_risk, D.model_flag & ~D.true_at_risk],
                       ["correct", "false_alarm"], "missed_at_risk")


def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return n10, n01, (binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan)


# ---------------------------------------------------------------- (A) clean contrast
outA = []
for cs in CLEAN:
    A = D[D.set == cs]
    for g in ["missed_at_risk", "false_alarm", "correct", "ALL"]:
        sub = A if g == "ALL" else A[A.group == g]
        piv = {m: sub.pivot(index="enrolment_id", columns="condition", values=m)
               for m in ["outreach", "assessment", "high", "low"]}
        for m, P in piv.items():
            for a, b in [("C3_rag", "C5_rag_risk"), ("C5_rag_risk", "C4_shap_rag"), ("C3_rag", "C4_shap_rag")]:
                n10, n01, p = mcnemar(P[a].astype(bool), P[b].astype(bool))
                outA.append({"llm": A.llm.iloc[0], "set": cs, "group": g, "n": len(P), "measure": m, "from": a,
                             "to": b, "share_from": P[a].mean(), "share_to": P[b].mean(), "only_from": n10,
                             "only_to": n01, "p_exact_mcnemar": p})
TA = pd.DataFrame(outA)
TA.to_csv(R / "anchoring_clean_contrast.csv", index=False)

# ---------------------------------------------------------------- (B) net benefit
nb = []
for (llm, c), g in D.groupby(["llm", "condition"]):
    pos, neg = g[g.true_at_risk], g[~g.true_at_risk]
    for flag in ["outreach", "high"]:
        nb.append({"llm": llm, "condition": c, "flag": flag, "n_at_risk": len(pos), "n_not": len(neg),
                   "sensitivity": pos[flag].mean(), "specificity": 1 - neg[flag].mean(),
                   "youden_J": pos[flag].mean() - neg[flag].mean(), "flag_rate": g[flag].mean()})
ref = D.drop_duplicates("enrolment_id")
nb.append({"llm": "predictive model", "condition": "risk >= 0.5", "flag": "model_flag",
           "n_at_risk": int(ref.true_at_risk.sum()), "n_not": int((~ref.true_at_risk).sum()),
           "sensitivity": ref[ref.true_at_risk].model_flag.mean(), "specificity": 1 - ref[~ref.true_at_risk].model_flag.mean(),
           "youden_J": ref[ref.true_at_risk].model_flag.mean() - ref[~ref.true_at_risk].model_flag.mean(),
           "flag_rate": ref.model_flag.mean()})
NB = pd.DataFrame(nb)
NB.to_csv(R / "net_benefit.csv", index=False)

tests = []
for llm, s, pairs in [("qwen3.5-9b", "main", [("C2_student_data", "C4_shap_rag"), ("C2_student_data", "C3_rag")]),
                      ("qwen3.5-9b (ablation session)", "ablation", [("C3_rag", "C5_rag_risk"), ("C5_rag_risk", "C4_shap_rag")]),
                      ("gemma-4-e4b", "gemma", [("C2_student_data", "C4_shap_rag")])]:
    g = D[D.set == s]
    for flag in ["outreach", "high"]:
        P = g.pivot(index="enrolment_id", columns="condition", values=flag).astype(bool)
        tr = g.drop_duplicates("enrolment_id").set_index("enrolment_id").true_at_risk.reindex(P.index)
        for a, b in pairs:
            for part, mask in [("sensitivity (at-risk)", tr), ("false-positive rate (not at-risk)", ~tr)]:
                n10, n01, p = mcnemar(P.loc[mask, a], P.loc[mask, b])
                tests.append({"llm": llm, "flag": flag, "from": a, "to": b, "part": part, "n": int(mask.sum()),
                              "share_from": P.loc[mask, a].mean(), "share_to": P.loc[mask, b].mean(),
                              "only_from": n10, "only_to": n01, "p_exact_mcnemar": p})
NT = pd.DataFrame(tests)
NT.to_csv(R / "net_benefit_tests.csv", index=False)

pd.set_option("display.width", 250)
print("=== (A) CLEAN CONTRASTS")
print(TA[TA.group == "ALL"].round(3).to_string())
print("=== (B) NET BENEFIT (all 100 students)")
print(NB.round(3).to_string())
print(NT.round(4).to_string())
