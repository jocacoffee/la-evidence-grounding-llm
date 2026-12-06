"""Step 19 - Table 2 rows for any output set (camera-ready: adds C3/C5/C4/C7 of the control2 sessions).

Same definitions as the paper's Table 2: UCR = mean per-output unsupported claim rate with a percentile bootstrap
95% CI over students (1000 resamples, seed from config); "facts" = mean per-output unsupported_fact_rate;
"infer." = pooled unsupported rate of inference-type claims (n in parentheses); coverage and factual consistency =
per-output means; "distinct" = share of distinct recommendation action texts.
Usage: python src/19_table2_rows.py main control2_gemma control2_qwen14b ...
Output: results/table2_rows.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
SEED = json.load(open(ROOT / "configs" / "config.json"))["seed"]
out = []
for s in sys.argv[1:]:
    df = pd.read_csv(R / f"eval_per_output_{s}.csv")
    aud = list(map(json.loads, open(R / f"eval_audit_{s}.jsonl")))
    outs = list(map(json.loads, open(R / f"llm_outputs_{s}.jsonl")))
    for c in df.condition.unique():
        d = df[df.condition == c].set_index("enrolment_id")
        st = d.index.values
        rng = np.random.default_rng(SEED)
        v = d.unsupported_claim_rate.values
        bs = [np.nanmean(v[rng.choice(len(st), len(st))]) for _ in range(1000)]
        inf = [u["supported"] for r in aud if r["condition"] == c for u in r["audit"]
               if u.get("is_claim") and u["kind"] == "inference"]
        txt = pd.Series([" ".join(x.get("action", "") for x in (o["parsed"] or {}).get("recommendations", []))
                         for o in outs if o["condition"] == c])
        out.append({"set": s, "condition": c, "n": len(d), "empty_outputs": int((d.n_claims == 0).sum()),
                    "ucr": np.nanmean(v), "ucr_lo": np.nanpercentile(bs, 2.5), "ucr_hi": np.nanpercentile(bs, 97.5),
                    "ucr_facts": d.unsupported_fact_rate.mean(), "ucr_infer": 1 - np.mean(inf) if inf else np.nan,
                    "n_infer": len(inf), "coverage": d.evidence_coverage.mean(),
                    "factual": d.factual_consistency.mean(), "distinct": txt.fillna("").nunique() / len(txt)})
T = pd.DataFrame(out)
T.to_csv(R / "table2_rows.csv", index=False)
pd.set_option("display.width", 250)
print(T.round(3).to_string())
