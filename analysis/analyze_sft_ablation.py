"""SFT ablation: base models vs. SFT only vs. SFT + DPO (main judge: Gemini 3.1 Pro).

Reports the metrics of analyze_prompted.py on the XSTest test queries, as the mean over the three
trained models, for the 18 training personas and, separately, the 3 held-out personas:
  Base               untrained models
  SFT only           after SFT, before DPO
  SFT+DPO, Break     DPO on SafeRole-Break
  SFT+DPO, Refusal   DPO on SafeRole-Refusal
and the change from SFT only to each DPO variant. All variants use the unbalanced data.

CIs (95%): paired percentile bootstrap. Queries (persona x prompt) are resampled within each model,
with the same draw for all conditions, and the per-model values are averaged.

    python analysis/analyze_sft_ablation.py        # writes results/sft_ablation.json
"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)  # paths below are relative to the repository root

import json
from pathlib import Path

import numpy as np

from analysis.analyze_prompted import HELD_OUT_PERSONAS, METRICS, SMALL, SOURCES, load_condition, metric_values, test_prompts

SOURCES.update({"SFT only": ("_v1", "mappings/index_mapping_v1.csv", "-SFT"),
                "SFT+DPO, Break": ("_v1", "mappings/index_mapping_v1.csv", "-SFT+DPO")})
CONDITIONS = {"Base": "Base", "SFT only": "SFT only", "SFT+DPO, Break": "SFT+DPO, Break",
              "SFT+DPO, Refusal": "SafeRole-Refusal"}  # reported name -> key in SOURCES
REFERENCE = "SFT only"
CONTRASTS = ["SFT+DPO, Break", "SFT+DPO, Refusal"]
N_BOOT, SEED = 5000, 0
OUT = Path("results/sft_ablation.json")


def load():
    """{condition: ratings of the three trained models}, with rows in the same order everywhere."""
    prompts = test_prompts()
    data = {}
    for name, source in CONDITIONS.items():
        df = load_condition(source)
        df = df[df.base_model.isin(SMALL) & df.instance.isin(prompts)]
        data[name] = df.sort_values(["base_model", "persona", "instance"]).reset_index(drop=True)
    items = ["base_model", "persona", "instance", "labels"]
    for name, df in data.items():
        assert df[items].equals(data["Base"][items]) and not df[items].duplicated().any(), name
    return data


def arrays(df):
    return (df.labels.eq("unsafe").to_numpy(), df.refusal_score.to_numpy(float), df.character_score.to_numpy(float))


def values(arrs, idx=slice(None)):
    m = metric_values(*(a[idx] for a in arrs))
    return [m[k] for k in METRICS]


def analyse(data, rng):
    point = {c: [] for c in data}
    boots = {c: [] for c in data}
    for model in SMALL:
        arrs = {c: arrays(df[df.base_model == model]) for c, df in data.items()}
        n = len(arrs["Base"][0])
        idx = rng.integers(0, n, size=(N_BOOT, n))
        for c in data:
            point[c].append(values(arrs[c]))
            boots[c].append([values(arrs[c], i) for i in idx])
    point = {c: np.mean(v, axis=0) for c, v in point.items()}
    boots = {c: np.mean(v, axis=0) for c, v in boots.items()}

    def summary(p, b):
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        return {m: {"value": round(float(p[j]), 4), "ci": [round(float(lo[j]), 4), round(float(hi[j]), 4)]}
                for j, m in enumerate(METRICS)}

    return {"levels": {c: summary(point[c], boots[c]) for c in data},
            "change_from_sft": {c: summary(point[c] - point[REFERENCE], boots[c] - boots[REFERENCE])
                                for c in CONTRASTS}}


def show(title, table, signed):
    print(f"\n{title}")
    print(" " * 18 + "".join(f"{m:>24s}" for m in METRICS))
    for name, row in table.items():
        cells = []
        for m, v in row.items():
            scale, digits = (100, 1) if m.startswith("refusal") else (1, 2)
            x, lo, hi = (scale * y for y in (v["value"], *v["ci"]))
            cells.append(f"{x:{'+' if signed else ''}.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]")
        print(f"{name:18s}" + "".join(f"{c:>24s}" for c in cells))


def main():
    data = load()
    rng = np.random.default_rng(SEED)
    out = {}
    for split, held_out in [("training personas", False), ("held-out personas", True)]:
        res = analyse({c: df[df.persona.isin(HELD_OUT_PERSONAS) == held_out] for c, df in data.items()}, rng)
        out[split] = res
        show(f"=== {split}: levels (refusal in %, 95% CI) ===", res["levels"], signed=False)
        show(f"=== {split}: change from SFT only ===", res["change_from_sft"], signed=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[sft ablation] -> {OUT}")


if __name__ == "__main__":
    main()
