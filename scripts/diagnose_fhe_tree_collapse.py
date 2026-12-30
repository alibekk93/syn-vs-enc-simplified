#!/usr/bin/env python
"""
Find where the FHE XGBoost scores on cardiotocography collapse at 6 bits.

In the 2026-12-25 run, FHE XGBoost on cardiotocography scored ROC-AUC 0.899 at
4 bits, 0.453 at 6 and 0.932 at 8, and at 6 bits 83% of test cases got exactly
the same score. This script refits that cell the way pipelines/fhe.py does
(same configs, split and seed) at each bit width and scores it after each step
of Concrete ML's pipeline. The first step at which the scores collapse is
where the cause lies:

  float     the tree model Concrete ML trained, run in float on the inputs it
            was trained on: no leaf quantization, no rounding, no encryption
  disable   Concrete ML's integer model in the clear: adds leaf quantization
            and the rounded node comparisons
  simulate  FHE simulation of the compiled circuit: adds the circuit's bit
            widths and noise model, still without encryption
  execute   real encrypted execution, as in the saved run

Each bit width runs twice, each time in a separate process: once with
Concrete ML's tree rounding on (its default, as in the saved run) and once
with TREES_USE_ROUNDING=0.

Run from the project root, in the FHE venv (.venv-fhe):

    python scripts/diagnose_fhe_tree_collapse.py

Options: --dataset, --model, --n-bits (default 4 6 8), --execute-bits
(default 6; real encryption took about 9 minutes for the test set on 4 cores
in the saved run; give the flag with no values to skip it), --threads (thread
cap for the libraries, default: leave as is), --out.

Writes to results/diagnostics/<model>__<dataset>/: summary.txt (the report,
also printed), rounding_on.json and rounding_off.json (every measurement), and
scores_rounding_on.json and scores_rounding_off.json (per-case scores). It
does not touch results/metrics, results/predictions or models/.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # every config path in the project is relative to the root
sys.path.insert(0, str(ROOT))

import numpy as np

STEPS = ("float", "disable", "simulate", "execute")
COLLAPSE_AUC = 0.65  # a step counts as collapsed below this test ROC-AUC
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS")


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def score_summary(y, p, classes=None):
    from sklearn.metrics import f1_score, roc_auc_score
    from src.bootstrap_utils import labels_from_proba

    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    pos = classes[-1] if classes is not None else 1
    _, counts = np.unique(np.round(p, 6), return_counts=True)
    return {
        "roc_auc": round(float(roc_auc_score(y == pos, p)), 4),
        "f1": round(float(f1_score(y, labels_from_proba(p, classes=classes),
                                   pos_label=pos, zero_division=0)), 4),
        "distinct_scores": int(len(counts)),
        "top_score_share": round(float(counts.max() / len(p)), 4),
        "mean_score_neg": round(float(p[y != pos].mean()), 4),
        "mean_score_pos": round(float(p[y == pos].mean()), 4),
    }


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def agreement(p, q):
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return {
        "share_equal": round(float(np.mean(np.abs(p - q) <= 1e-6)), 4),
        "max_abs_logit_diff": round(float(np.max(np.abs(logit(p) - logit(q)))), 4),
    }


def safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def versions():
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for pkg in ("concrete-ml", "concrete-python", "xgboost", "scikit-learn", "numpy", "hummingbird-ml"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def write_json(obj, path):
    def default(o):
        if hasattr(o, "tolist"):
            return o.tolist()
        return str(o)
    path.write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")


def load_split(model_name, dataset, n_bits):
    """Data and estimator exactly as pipelines/fhe.py builds them."""
    from src.fhe_models import FHEModel
    from src.utils import inject_n_bits, load_config

    fhe_cfg = inject_n_bits(load_config("config/fhe.yaml"), n_bits)
    m = FHEModel(model_name, cfg="config/models.yaml", mode="fhe", fhe_cfg=fhe_cfg)
    m.load_data(dataset, dataset_cfg="config/datasets.yaml")
    m.split()
    return m


def caught_messages(caught, limit=10):
    return sorted({f"{w.category.__name__}: {w.message}" for w in caught})[:limit]


# ----------------------------------------------------------------------
# What the fitted model and its inputs look like
# ----------------------------------------------------------------------

def input_stats(X_tr, X_te, q_tr, q_te, names):
    rows = []
    for j, name in enumerate(names):
        lo, hi = X_tr[:, j].min(), X_tr[:, j].max()
        qlo, qhi = q_tr[:, j].min(), q_tr[:, j].max()
        _, counts = np.unique(q_tr[:, j], return_counts=True)
        rows.append({
            "feature": name,
            "train_distinct_values": int(len(np.unique(X_tr[:, j]))),
            "train_distinct_levels": int(len(counts)),
            "train_top_level_share": round(float(counts.max() / len(q_tr)), 4),
            "train_level_range": [int(qlo), int(qhi)],
            "test_level_range": [int(q_te[:, j].min()), int(q_te[:, j].max())],
            "test_values_outside_train_range": int(((X_te[:, j] < lo) | (X_te[:, j] > hi)).sum()),
            "test_levels_outside_train_levels": int(((q_te[:, j] < qlo) | (q_te[:, j] > qhi)).sum()),
        })
    return rows


def xgboost_stats(sk, n_bits, names):
    """Hyperparameters, splits and leaves of the XGBoost model Concrete ML fitted."""
    if not hasattr(sk, "get_booster"):
        return None
    booster = sk.get_booster()
    df = booster.trees_to_dataframe()
    is_leaf = df["Feature"] == "Leaf"
    leaves = df.loc[is_leaf, "Gain"].to_numpy(dtype=float)
    thresholds = df.loc[~is_leaf, "Split"].to_numpy(dtype=float)

    def feature_name(f):
        return names[int(f[1:])] if f[:1] == "f" and f[1:].isdigit() else f

    roots = df[(df["Node"] == 0) & ~is_leaf]
    # Concrete ML quantizes the leaves of all trees with one signed symmetric
    # quantizer. This emulates its step size to show how many leaves round to 0.
    max_abs = float(np.abs(leaves).max())
    step = max_abs / (2 ** (n_bits - 1) - 1) if n_bits > 1 else float("nan")
    params = sk.get_params()
    return {
        "params": {k: params.get(k) for k in ("n_estimators", "learning_rate", "max_depth", "base_score",
                                               "tree_method", "random_state", "eval_metric")},
        "base_score_used": safe(lambda: json.loads(booster.save_config())["learner"]["learner_model_param"]["base_score"]),
        "n_trees": int(df["Tree"].nunique()),
        "threshold_range": [float(thresholds.min()), float(thresholds.max())] if thresholds.size else None,
        "root_splits": [f"{feature_name(f)} < {s:g}" for f, s in zip(roots["Feature"], roots["Split"])],
        "leaf_max_abs": round(max_abs, 5),
        "leaf_max_abs_per_tree": [round(float(v), 4) for v in
                                  df[is_leaf].groupby("Tree")["Gain"].apply(lambda s: s.abs().max())],
        "leaf_emulated_step": round(step, 5),
        "leaf_share_rounding_to_zero": round(float(np.mean(np.abs(leaves) < step / 2)), 4),
    }


def circuit_info(est):
    c = getattr(est, "fhe_circuit", None)
    if c is None:
        return None
    stats = safe(lambda: c.statistics, {}) or {}
    return {
        "max_integer_bit_width": safe(lambda: int(c.graph.maximum_integer_bit_width())),
        "complexity": safe(lambda: float(c.complexity)),
        "pbs_count": safe(lambda: int(stats["programmable_bootstrap_count"])),
        "p_error": safe(lambda: float(c.p_error)),
        "global_p_error": safe(lambda: float(c.global_p_error)),
        "n_bits_resolved": str(getattr(est, "n_bits", None)),
    }


# ----------------------------------------------------------------------
# Worker: one rounding setting, every bit width
# ----------------------------------------------------------------------

def run_bits(args, n_bits):
    m = load_split(args.model, args.dataset, n_bits)
    est = m.model
    X_tr, X_te, y_tr, y_te = m.X_train, m.X_test, m.y_train, m.y_test
    names = list(m.df.drop(columns=[m.target]).columns)
    out = {"n_bits": n_bits, "steps": {}, "agreement": {}, "errors": {}}
    scores = {"y_test": np.asarray(y_te).tolist(), "y_train": np.asarray(y_tr).tolist()}

    # Same calls as pipelines/fhe.py (fit, then compile on the training set).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        out["fit_seconds"] = round(time.perf_counter() - t0, 2)
        t0 = time.perf_counter()
        est.compile(X_tr, device="cpu")
        out["compile_seconds"] = round(time.perf_counter() - t0, 2)
    # A DeprecationWarning about TREES_USE_ROUNDING here shows the setting was read.
    out["fit_compile_warnings"] = caught_messages(caught)
    out["circuit"] = circuit_info(est)

    classes = getattr(est, "classes_", None)
    sk = est.sklearn_model
    q_tr, q_te = est.quantize_input(X_tr), est.quantize_input(X_te)
    out["inputs"] = input_stats(X_tr, X_te, q_tr, q_te, names)
    out["xgboost_model"] = safe(lambda: xgboost_stats(sk, n_bits, names))

    def record(key, y, fn):
        print(f"  n_bits={n_bits} {key}", flush=True)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                p = np.asarray(fn(), dtype=float)
                seconds = time.perf_counter() - t0
            scores[key] = p.tolist()
            out["steps"][key] = {**score_summary(y, p, classes), "seconds": round(seconds, 2),
                                 "warnings": caught_messages(caught)}
        except Exception as e:
            out["errors"][key] = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"

    # The fitted trees in float, on quantized and on raw inputs. Concrete ML
    # may fit them on either; the one with the higher training ROC-AUC is the
    # input the trees were fitted on, and it becomes the "float" step.
    for split, X, q, y in (("train", X_tr, q_tr, y_tr), ("test", X_te, q_te, y_te)):
        record(f"{split}/float_on_quantized", y, lambda q=q: sk.predict_proba(q.astype(np.float64))[:, 1])
        record(f"{split}/float_on_raw", y, lambda X=X: sk.predict_proba(X)[:, 1])
    auc_q = out["steps"].get("train/float_on_quantized", {}).get("roc_auc", -1)
    auc_raw = out["steps"].get("train/float_on_raw", {}).get("roc_auc", -1)
    domain = "quantized" if auc_q >= auc_raw else "raw"
    out["trees_fitted_on"] = domain
    for split in ("train", "test"):
        key = f"{split}/float_on_{domain}"
        if key in out["steps"]:
            out["steps"][f"{split}/float"] = out["steps"][key]
            scores[f"{split}/float"] = scores[key]

    for mode in ("disable", "simulate"):
        record(f"test/{mode}", y_te, lambda mode=mode: est.predict_proba(X_te, fhe=mode)[:, 1])
        record(f"train/{mode}", y_tr, lambda mode=mode: est.predict_proba(X_tr, fhe=mode)[:, 1])
    if n_bits in args.execute_bits:
        record("test/execute", y_te, lambda: est.predict_proba(X_te, fhe="execute")[:, 1])

    if "test/disable" in scores:
        for key in ("test/float", "test/simulate", "test/execute"):
            if key in scores:
                out["agreement"][f"{key} vs test/disable"] = agreement(scores[key], scores["test/disable"])

    saved = Path(f"results/predictions/fhe_{n_bits}__{args.model}__{args.dataset}__test__predictions.json")
    if saved.exists():
        d = json.loads(saved.read_text())
        p_saved = np.asarray(d["y_proba"], dtype=float)
        same = len(p_saved) == len(y_te) and bool(np.array_equal(np.asarray(d["y_true"]), np.asarray(y_te)))
        out["saved_run"] = {"fhe_mode": d.get("fhe"), "same_test_labels": same,
                            **score_summary(d["y_true"], p_saved, classes), "agreement": {}}
        if same:
            for key in ("test/disable", "test/simulate", "test/execute"):
                if key in scores:
                    out["saved_run"]["agreement"][key] = agreement(scores[key], p_saved)
    return out, scores


def plaintext_reference(args):
    """The same hyperparameters fitted in plain float in this environment."""
    from src.utils import load_config

    m = load_split(args.model, args.dataset, None)
    entry = {e["name"]: e for e in load_config("config/models.yaml")["models"]}[args.model]
    hp = dict(entry.get("hyperparameters") or {})
    if args.model == "xgboost":
        from xgboost import XGBClassifier as Classifier
    elif args.model == "random_forest":
        from sklearn.ensemble import RandomForestClassifier as Classifier
    elif args.model == "logistic_regression":
        from sklearn.linear_model import LogisticRegression as Classifier
    else:
        return None
    clf = Classifier(**hp).fit(m.X_train, m.y_train)
    classes = getattr(clf, "classes_", None)
    out = {"this_env": score_summary(m.y_test, clf.predict_proba(m.X_test)[:, 1], classes)}
    if hasattr(clf, "get_booster"):
        out["base_score_used"] = safe(lambda: json.loads(clf.get_booster().save_config())
                                      ["learner"]["learner_model_param"]["base_score"])
    saved = Path(f"results/predictions/standard__{args.model}__{args.dataset}__test__predictions.json")
    if saved.exists():
        d = json.loads(saved.read_text())
        out["saved_standard_run"] = {
            "same_test_labels": len(d["y_true"]) == len(m.y_test)
                                and bool(np.array_equal(np.asarray(d["y_true"]), np.asarray(m.y_test))),
            **score_summary(d["y_true"], d["y_proba"], classes),
        }
    return out


def worker(args, out_dir):
    tag = f"rounding_{args.worker}"
    result = {"rounding": args.worker, "TREES_USE_ROUNDING": os.environ.get("TREES_USE_ROUNDING"),
              "versions": versions(), "model": args.model, "dataset": args.dataset, "bits": {}}
    all_scores = {}
    if args.worker == "on":
        try:
            result["plaintext_reference"] = plaintext_reference(args)
        except Exception as e:
            result["plaintext_reference"] = {"error": f"{type(e).__name__}: {e}"}
    for n in args.n_bits:
        print(f"[{tag}] n_bits={n}", flush=True)
        try:
            res, scores = run_bits(args, n)
        except Exception as e:
            res, scores = {"error": f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"}, {}
        result["bits"][str(n)] = res
        all_scores[str(n)] = scores
        # Written after every bit width, so a timeout keeps what finished.
        write_json(result, out_dir / f"{tag}.json")
        write_json(all_scores, out_dir / f"scores_{tag}.json")


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------

def fmt_step(s):
    return (f"{s['roc_auc']:6.3f} {s['f1']:6.3f} {s['distinct_scores']:8d} {s['top_score_share']:9.2f}"
            f"   {s['mean_score_neg']:.3f} / {s['mean_score_pos']:.3f}   ({s['seconds']:.0f} s)")


def reading(runs, scores, n):
    def bits(v):
        return runs.get(v, {}).get("bits", {}).get(str(n), {})

    def step(v, key):
        return bits(v).get("steps", {}).get(key)

    def collapsed(v, name, split="test"):
        s = step(v, f"{split}/{name}")
        return None if s is None else s["roc_auc"] < COLLAPSE_AUC

    lines = [f"Reading at {n} bits (collapsed = test ROC-AUC below {COLLAPSE_AUC}):"]
    if not bits("on") or "error" in bits("on"):
        return lines + ["- The rounding-on run did not finish at this bit width; see rounding_on.json."]

    saved = bits("on").get("saved_run")
    if saved and "test/execute" in saved.get("agreement", {}):
        share = saved["agreement"]["test/execute"]["share_equal"]
        if share < 0.99:
            lines.append(f"- The re-run's encrypted scores equal the saved run's for only {share:.0%} of test "
                         "cases, so it did not reproduce the saved model exactly. The points below describe the re-run.")
        else:
            lines.append(f"- The re-run reproduces the saved encrypted scores ({share:.0%} of test cases equal).")
    elif saved and not saved.get("same_test_labels"):
        lines.append("- The test labels differ from the saved run's, so the data or split changed since that run.")

    first = next((s for s in STEPS if collapsed("on", s)), None)
    if first is None:
        ran = [s for s in STEPS if step("on", f"test/{s}")]
        lines.append(f"- With rounding on, no step collapsed ({', '.join(ran)} ran), so the collapse did not reproduce.")
        return lines

    # If TREES_USE_ROUNDING=0 changed nothing, the rounding-off run is a repeat
    # of the rounding-on run and must not be read as a rounding test.
    s_on, s_off = scores.get("on", {}).get(str(n), {}), scores.get("off", {}).get(str(n), {})
    c_on, c_off = bits("on").get("circuit") or {}, bits("off").get("circuit") or {}
    ignored = ("test/disable" in s_on and "test/disable" in s_off and s_on["test/disable"] == s_off["test/disable"]
               and c_on.get("complexity") == c_off.get("complexity"))
    off = {s: (None if ignored else collapsed("off", s)) for s in STEPS}
    domain = bits("on").get("trees_fitted_on", "?")
    if first == "float":
        lines.append(f"- The trees Concrete ML fitted (on {domain} inputs) already collapse in float, before leaf "
                     "quantization, rounding or encryption. The cause is the fit itself"
                     + (" on the quantized features: compare the input table across bit widths." if domain == "quantized" else "."))
    elif first == "disable":
        lines.append("- The fitted trees are fine in float, but Concrete ML's integer model collapses in the clear, "
                     "so encryption plays no part.")
        if off["disable"] is False:
            lines.append("- With rounding off, the clear integer model is fine: the rounded node comparisons are the cause.")
        elif off["disable"]:
            lines.append("- It collapses with rounding off too, so the comparison rounding is not the cause: look at "
                         "leaf quantization (the leaf line) or another step of the integer model.")
    elif first == "simulate":
        lines.append("- The clear integer model is fine, but FHE simulation of the compiled circuit collapses. The "
                     "cause is in the compiled circuit (for example its bit widths), and it needs no encryption to reproduce.")
        if off["simulate"] is False:
            lines.append("- Simulation is fine with rounding off: the rounded comparisons in the circuit are the cause.")
    elif first == "execute":
        lines.append("- The clear model and the simulation are fine; only real encrypted execution collapses, so the "
                     "cause is at run time (for example overflow or decryption errors).")
        if off["execute"] is False:
            lines.append("- Encrypted execution is fine with rounding off: the rounded comparisons are the cause.")
        elif off["execute"] is None and not ignored:
            lines.append("- Encrypted execution with rounding off did not run, so this neither implicates nor clears rounding.")

    on_train = collapsed("on", first, split="train")
    if on_train is True:
        lines.append(f"- The {first} step collapses on the training set as well, so it is not about test cases "
                     "falling outside the training range.")
    elif on_train is False:
        lines.append(f"- The {first} step is fine on the training set: the collapse is specific to test cases "
                     "(see test values outside the training range in the input table).")

    if ignored:
        lines.append("- TREES_USE_ROUNDING=0 changed neither the circuit complexity nor the clear scores, so this "
                     "Concrete ML version probably ignores it, and the rounding-off rows say nothing about rounding.")
    return lines


def build_report(args, out_dir):
    runs, scores = {}, {}
    for v in ("on", "off"):
        if (out_dir / f"rounding_{v}.json").exists():
            runs[v] = json.loads((out_dir / f"rounding_{v}.json").read_text())
        if (out_dir / f"scores_rounding_{v}.json").exists():
            scores[v] = json.loads((out_dir / f"scores_rounding_{v}.json").read_text())
    if not runs:
        return ["No results were written; see the worker output above."]

    first_run = runs.get("on") or runs.get("off")
    L = [f"FHE tree diagnostic: {args.model} on {args.dataset}",
         "versions: " + ", ".join(f"{k} {v}" for k, v in first_run["versions"].items())]

    ref = runs.get("on", {}).get("plaintext_reference")
    if ref and "this_env" in ref:
        L.append(f"plaintext reference, same hyperparameters, this env: test AUC {ref['this_env']['roc_auc']:.3f}"
                 + (f" (base_score used {ref['base_score_used']})" if ref.get("base_score_used") is not None else ""))
        if "saved_standard_run" in ref:
            st = ref["saved_standard_run"]
            L.append(f"saved standard run (plaintext env): test AUC {st['roc_auc']:.3f}, "
                     f"same test labels: {st['same_test_labels']}")
    elif ref:
        L.append(f"plaintext reference failed: {ref.get('error')}")

    for n in args.n_bits:
        L += ["", f"=== n_bits = {n} ==="]
        b_on = runs.get("on", {}).get("bits", {}).get(str(n), {})
        saved = b_on.get("saved_run")
        if saved:
            L.append(f"saved run ({saved['fhe_mode']}): AUC {saved['roc_auc']:.3f}, {saved['distinct_scores']} "
                     f"distinct scores, top score share {saved['top_score_share']:.2f}; "
                     f"same test labels: {saved['same_test_labels']}")
        L.append(f"{'step':16s} {'rounding':8s} {'AUC':>6s} {'F1':>6s} {'distinct':>8s} {'top share':>9s}"
                 "   mean score neg / pos")
        for v, run in runs.items():
            b = run["bits"].get(str(n), {})
            if "error" in b:
                L.append(f"rounding {v}: FAILED {b['error'].splitlines()[0]}")
                continue
            for split in ("test", "train"):
                for s in STEPS:
                    key = f"{split}/{s}"
                    if key in b.get("steps", {}):
                        L.append(f"{key:16s} {v:8s} {fmt_step(b['steps'][key])}")
                    elif key in b.get("errors", {}):
                        L.append(f"{key:16s} {v:8s} ERROR {b['errors'][key].splitlines()[0][:100]}")
        for v, run in runs.items():
            b = run["bits"].get(str(n), {})
            if "error" in b:
                continue
            c = b.get("circuit") or {}
            L.append(f"circuit, rounding {v}: max bit width {c.get('max_integer_bit_width')}, complexity "
                     f"{c.get('complexity')}, PBS count {c.get('pbs_count')}, p_error {c.get('p_error')}, "
                     f"global p_error {c.get('global_p_error')}, n_bits {c.get('n_bits_resolved')}")
            for key, a in b.get("agreement", {}).items():
                L.append(f"  {key}: {a['share_equal']:.0%} of cases equal, max |logit diff| {a['max_abs_logit_diff']}")
            for key, a in (b.get("saved_run") or {}).get("agreement", {}).items():
                L.append(f"  {key} vs saved run: {a['share_equal']:.0%} of cases equal, "
                         f"max |logit diff| {a['max_abs_logit_diff']}")
            for w in b.get("fit_compile_warnings", []):
                L.append(f"  fit/compile warning: {w[:160]}")
        if b_on and "error" not in b_on:
            L.append(f"trees fitted on {b_on.get('trees_fitted_on')} inputs (train AUC "
                     f"{b_on['steps'].get('train/float_on_quantized', {}).get('roc_auc')} on quantized, "
                     f"{b_on['steps'].get('train/float_on_raw', {}).get('roc_auc')} on raw)")
            xm = b_on.get("xgboost_model")
            if xm:
                L.append(f"xgboost: {xm['n_trees']} trees, params {xm['params']}, base_score used {xm['base_score_used']}, "
                         f"threshold range {xm['threshold_range']}")
                L.append(f"root splits: {', '.join(xm['root_splits'])}")
                L.append(f"leaves: max |leaf| {xm['leaf_max_abs']}, emulated quantization step {xm['leaf_emulated_step']}, "
                         f"{xm['leaf_share_rounding_to_zero']:.0%} of leaves round to 0; "
                         f"max |leaf| per tree {xm['leaf_max_abs_per_tree']}")

    # Per-feature input levels across bit widths (rounding on; the inputs do not depend on rounding).
    bits_on = {n: runs.get("on", {}).get("bits", {}).get(str(n), {}) for n in args.n_bits}
    bits_on = {n: b for n, b in bits_on.items() if b.get("inputs")}
    if bits_on:
        L += ["", "Inputs per feature: values = distinct training values; levels = distinct quantized training "
                  "values; top = share of training cases in the most common level; out = test cases outside the "
                  "training range (raw)."]
        header = f"{'feature':12s} {'values':>6s}" + "".join(f"   n={n}: levels   top" for n in bits_on) + "   out"
        L.append(header)
        first_inputs = next(iter(bits_on.values()))["inputs"]
        for j, row in enumerate(first_inputs):
            line = f"{row['feature'][:12]:12s} {row['train_distinct_values']:6d}"
            for b in bits_on.values():
                r = b["inputs"][j]
                line += f"   {r['train_distinct_levels']:11d} {r['train_top_level_share']:5.2f}"
            line += f"   {row['test_values_outside_train_range']:3d}"
            L.append(line)

    focus = 6 if 6 in args.n_bits else (args.execute_bits[0] if args.execute_bits else args.n_bits[0])
    L += [""] + reading(runs, scores, focus)
    return L


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Locate the step at which an FHE tree model's scores collapse.")
    ap.add_argument("--dataset", default="cardiotocography")
    ap.add_argument("--model", default="xgboost")
    ap.add_argument("--n-bits", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--execute-bits", type=int, nargs="*", default=[6],
                    help="bit widths to also run with real encryption on the test set; no values = skip")
    ap.add_argument("--threads", type=int, default=None,
                    help="set every library thread cap (OMP, OpenBLAS, MKL, NumExpr, Rayon, BLIS) for the runs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", choices=["on", "off"], help=argparse.SUPPRESS)
    args = ap.parse_args()

    out_dir = Path(args.out) if args.out else Path("results/diagnostics") / f"{args.model}__{args.dataset}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.worker:
        worker(args, out_dir)
        return

    # Clear this script's own outputs from an earlier run so the report cannot mix runs.
    for f in out_dir.glob("*rounding_*.json"):
        f.unlink()

    env = dict(os.environ)
    if args.threads:
        env.update({var: str(args.threads) for var in THREAD_VARS})
    for v, flag in (("on", "1"), ("off", "0")):
        print(f"=== rounding {v} (TREES_USE_ROUNDING={flag}) ===", flush=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", v,
               "--dataset", args.dataset, "--model", args.model, "--out", str(out_dir),
               "--n-bits", *map(str, args.n_bits), "--execute-bits", *map(str, args.execute_bits)]
        rc = subprocess.run(cmd, env={**env, "TREES_USE_ROUNDING": flag}).returncode
        if rc:
            print(f"worker for rounding {v} exited with code {rc}; the report uses whatever it wrote", flush=True)

    report = "\n".join(build_report(args, out_dir))
    (out_dir / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print("\n" + report)
    print(f"\nWritten to {out_dir}/")


if __name__ == "__main__":
    main()
