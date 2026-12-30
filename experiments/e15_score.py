"""Score E15 (Q1-Q6 as registered 2026-12-29 in PREDICTIONS.md) from results/e15/round*.json.

Means over rounds (min and max also given). Behavioural classes on D1 (registered class rules):
TRIM reader: flip -> T and twist -> original label, each >= 0.9; winding computer: twist -> 1 - W
>= 0.9; local voter: flip -> original and twist -> original, each >= 0.9. For the forest, Q1
scores the twist criterion only (its flip response is reported), so Q2 applies to it if Q1 passes.

    uv run experiments/e15_score.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e15"


def get(r, path):
    for p in path.split("."):
        r = r[p]
    return r


def stat(rounds, path):
    v = np.array([get(r, path) for r in rounds], dtype=float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def main() -> None:
    rounds = [json.loads(p.read_text()) for p in sorted(OUT.glob("round*.json"))]
    S = {"n_rounds": len(rounds)}
    m = lambda path: stat(rounds, path)["mean"]  # noqa: E731
    table = {}
    for ds, learners in (("D1", ["cnn_z", "cnn_p", "forest", "tree"]), ("D2", ["cnn_z", "cnn_p", "forest"])):
        for ln in learners:
            k = f"{ds}_{ln}"
            row = {"acc_val": stat(rounds, f"{k}.acc_val"), "acc_test": stat(rounds, f"{k}.acc_test")}
            if "behaviour" in rounds[0][k]:
                row["behaviour"] = {b: stat(rounds, f"{k}.behaviour.{b}") for b in rounds[0][k]["behaviour"] if b != "n"}
            if ds == "D2" and ln != "forest":
                row["acc_extrap_absW3"] = stat(rounds, f"{k}.acc_extrap_absW3")
            table[k] = row
    S["table"] = table

    def cls(k):
        b = {x: m(f"{k}.behaviour.{x}") for x in ("flip_agree_T", "flip_keep", "twist_keep", "twist_agree_new")}
        if b["flip_agree_T"] >= 0.9 and b["twist_keep"] >= 0.9:
            return "TRIM reader"
        if b["twist_agree_new"] >= 0.9:
            return "winding computer"
        if b["flip_keep"] >= 0.9 and b["twist_keep"] >= 0.9:
            return "local voter"
        return "none"
    S["D1_class"] = {ln: cls(f"D1_{ln}") for ln in ("cnn_z", "cnn_p", "forest", "tree")}

    q = {}
    q1z = {"acc_val>=0.99": m("D1_cnn_z.acc_val") >= 0.99, "acc_test>=0.99": m("D1_cnn_z.acc_test") >= 0.99,
           "flip_agree_T>=0.9": m("D1_cnn_z.behaviour.flip_agree_T") >= 0.9,
           "twist_keep>=0.9": m("D1_cnn_z.behaviour.twist_keep") >= 0.9}
    q1f = {"acc_val>=0.99": m("D1_forest.acc_val") >= 0.99, "acc_test>=0.95": m("D1_forest.acc_test") >= 0.95,
           "twist_keep>=0.9": m("D1_forest.behaviour.twist_keep") >= 0.9}
    q["Q1"] = {"cnn_z": q1z, "forest": q1f, "pass": all(q1z.values()) and all(q1f.values())}

    readers = []
    if all(v for kk, v in q1z.items() if "flip" in kk or "twist" in kk):
        readers.append("cnn_z")
    if q1f["twist_keep>=0.9"]:
        readers.append("forest")
    readers += [ln for ln in ("cnn_p", "tree") if S["D1_class"][ln] == "TRIM reader"]
    q2 = {}
    for ln in readers:
        key = "attr" if ln in ("forest", "tree") else "attr_val"
        for meth in rounds[0][f"D1_{ln}"][key]:
            v = m(f"D1_{ln}.{key}.{meth}.nbhd")
            q2[f"{ln}.{meth}"] = {"nbhd_share": v, "pass": v >= 0.5}
    q["Q2"] = {"applies_to": readers, "items": q2, "pass": bool(q2) and all(x["pass"] for x in q2.values())}

    q3, q4, q5, q6 = {}, {}, {}, {}
    for ln in ("cnn_z", "cnn_p"):
        k = f"D2_{ln}"
        q3[ln] = {"acc_val>=0.95": m(f"{k}.acc_val") >= 0.95, "acc_test>=0.85": m(f"{k}.acc_test") >= 0.85,
                  "twist_agree_new>=0.9": m(f"{k}.behaviour.twist_agree_new") >= 0.9}
        sh = m(f"{k}.attr_val.shap.cos_ideal_W.median")
        q5[ln] = {"shap_cos": sh, "pass": sh >= 0.8}
        gi, ig = m(f"{k}.attr_val.grad_input.cos_ideal_W.median"), m(f"{k}.attr_val.ig_zero.cos_ideal_W.median")
        q6[ln] = {"grad_input_cos": gi, "ig_zero_cos": ig, "shap_cos": sh,
                  "pass": gi <= sh - 0.2 and ig <= sh - 0.2}
    q4 = {"coboundary_r2": stat(rounds, "D2_cnn_p.local_fit.coboundary.r2"),
          "plain_r2": stat(rounds, "D2_cnn_p.local_fit.plain.r2"),
          "a": stat(rounds, "D2_cnn_p.local_fit.coboundary.a"),
          "F_coef_norm": stat(rounds, "D2_cnn_p.local_fit.coboundary.F_coef_norm"),
          "cancellation_median": stat(rounds, "D2_cnn_p.cancellation.median")}
    q4["pass_a"] = q4["coboundary_r2"]["mean"] >= 0.9
    q4["pass_b"] = q4["cancellation_median"]["mean"] <= 0.3
    q["Q3"] = {"items": q3, "pass": all(all(v.values()) for v in q3.values())}
    q["Q4"] = q4
    q["Q5"] = {"items": q5, "pass": all(v["pass"] for v in q5.values())}
    q["Q6"] = {"items": q6, "pass": all(v["pass"] for v in q6.values())}
    winders = [ln for ln in ("cnn_z", "cnn_p") if q3[ln]["twist_agree_new>=0.9"]]
    q["falsifier_fired"] = (bool(readers) and not q["Q2"]["pass"]) or any(not q5[ln]["pass"] for ln in winders)
    S["scores"] = q

    rep = {}
    for k in ("D1_cnn_z", "D1_cnn_p"):
        for sset in ("attr_val", "attr_test"):
            for meth in ("grad_input", "ig_zero", "shap"):
                rep[f"{k}.{sset}.{meth}"] = {x: m(f"{k}.{sset}.{meth}.{x}") for x in ("trim", "nbhd")}
                rep[f"{k}.{sset}.{meth}"].update({f"cos_{i}": m(f"{k}.{sset}.{meth}.cos_ideal_{i}.median") for i in "TW"})
    for k in ("D1_forest", "D1_tree"):
        for meth in rounds[0][k]["attr"]:
            rep[f"{k}.{meth}"] = {x: m(f"{k}.attr.{meth}.{x}") for x in ("trim", "nbhd")}
    for k in ("D2_cnn_z", "D2_cnn_p"):
        for meth in ("grad_input", "ig_zero", "shap"):
            rep[f"{k}.{meth}"] = {x: m(f"{k}.attr_val.{meth}.{x}") for x in ("trim", "nbhd")}
            rep[f"{k}.{meth}"].update({f"cos_{i}": m(f"{k}.attr_val.{meth}.cos_ideal_{i}.median") for i in "TW"})
    rep["D2_forest.impurity"] = {x: m(f"D2_forest.impurity.{x}") for x in ("trim", "nbhd")}
    S["attribution_shares"] = rep
    S["epochs"] = {k: stat(rounds, f"{k}.train.epochs") for k in ("D1_cnn_z", "D1_cnn_p", "D2_cnn_z", "D2_cnn_p")}
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
