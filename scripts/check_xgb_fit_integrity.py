"""Check whether xgboost trains correctly in this venv.

The saved Dec 25 FHE XGBoost models for cardiotocography are internally
inconsistent. Tree 0's root hessian is far below n_train * p0 * (1 - p0), and
some leaves are larger than one boosting step can produce. Gradient statistics
were lost during the fit itself, even though the inputs, the hyperparameters
and the xgboost version were all correct. The 4-bit model in the Dec 30
diagnostic run has the same defect.

This script fits the same xgboost model on the same split, each time in a fresh
process, and checks every tree of every booster:

  imports   plain (xgboost only), torch (torch imported first),
            concrete (concrete.ml imported first, as src/fhe_models.py does),
            concrete-fit (Concrete ML's XGBClassifier built by src/fhe_models.FHEModel,
            exactly as the pipeline fits it, so it includes the n_jobs=1 fix)
  threads   OMP_NUM_THREADS and the other pools = 1, 4, 32 (the pipeline used 4)
  inputs    raw (processed CSV), q4 / q6 (per-feature uniform quantization to
            4 or 6 bits, as Concrete ML does before fitting its trees)

Each process fits twice, to show whether the first fit differs from the second.

Checks per tree k (p_i = predicted probability before tree k):
  hessian   root sum_hessian equals sum_i p_i (1 - p_i) (relative error < 1e-3)
  leaves    every |leaf| <= eta / min_i min(p_i, 1 - p_i), the largest value one
            logistic-loss step can produce

Run from the repository root in the venv to test, e.g.
    python -u scripts/check_xgb_fit_integrity.py
Writes results/diagnostics/xgb_fit_integrity__<venv>.txt.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET, TARGET = "cardiotocography", "NSP"
IMPORTS = ("plain", "torch", "concrete", "concrete-fit")
THREADS = (1, 4, 32)
INPUTS = ("raw", "q4", "q6")
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS", "BLIS_NUM_THREADS")


def openmp_libs():
    """OpenMP runtimes mapped into this process (Linux only)."""
    try:
        lines = Path("/proc/self/maps").read_text().splitlines()
    except OSError:
        return ["(no /proc/self/maps)"]
    paths = {parts[5] for parts in (l.split() for l in lines) if len(parts) >= 6}
    return sorted("/".join(Path(p).parts[-3:]) for p in paths
                  if Path(p).name.lower().startswith(("libgomp", "libomp", "libiomp")))


def check(sk, X_tr, X_te, y_te, eta):
    """Internal consistency of a fitted xgboost classifier, tree by tree."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    model = json.loads(sk.get_booster().save_raw(raw_format="json"))["learner"]
    p0 = float(str(model["learner_model_param"]["base_score"]).strip("[]"))
    trees = model["gradient_booster"]["model"]["trees"]
    hess_err, leaf_viol, worst = 0.0, [], []
    for k, t in enumerate(trees):
        if k == 0:
            p = np.full(len(X_tr), p0)
        else:
            margin = sk.predict(X_tr, output_margin=True, iteration_range=(0, k))
            p = 1.0 / (1.0 + np.exp(-margin))
        expected = float(np.sum(p * (1 - p)))
        hess_err = max(hess_err, abs(t["sum_hessian"][0] - expected) / expected)
        bound = eta / float(np.min(np.minimum(p, 1 - p)))
        leaf = max(abs(v) for v, c in zip(t["split_conditions"], t["left_children"]) if c == -1)
        if leaf > bound * (1 + 1e-4):
            leaf_viol.append(k)
            worst.append(f"tree {k}: |leaf| {leaf:.3f} > {bound:.3f}")
    return {
        "auc": round(float(roc_auc_score(y_te, sk.predict_proba(X_te)[:, 1])), 4),
        "tree0_root_hessian": round(trees[0]["sum_hessian"][0], 2),
        "tree0_expected": round(len(X_tr) * p0 * (1 - p0), 2),
        "max_rel_hessian_error": round(hess_err, 5),
        "trees_over_leaf_bound": leaf_viol,
        "worst": worst[:3],
        "ok": hess_err < 1e-3 and not leaf_viol,
    }


def child(imp, inp):
    import numpy as np
    if imp == "torch":
        import torch  # noqa: F401
    elif imp.startswith("concrete"):
        import concrete.ml.sklearn  # noqa: F401
    import pandas as pd
    import xgboost
    import yaml
    from sklearn.model_selection import train_test_split

    cfg = yaml.safe_load((ROOT / "config/models.yaml").read_text())
    hp = dict(next(m for m in cfg["models"] if m["name"] == "xgboost")["hyperparameters"])
    eta = hp.get("learning_rate", 0.3)
    df = pd.read_csv(ROOT / f"data/processed/{DATASET}.csv")
    X, y = df.drop(columns=[TARGET]).values, df[TARGET].values
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg.get("test_size", 0.2), random_state=cfg.get("random_seed", 42),
        stratify=y if cfg.get("stratify", False) else None)

    fits = []
    for _ in range(2):
        if imp == "concrete-fit":
            # The estimator exactly as the FHE pipeline builds it.
            sys.path.insert(0, str(ROOT))
            from src.fhe_models import FHEModel
            from src.utils import inject_n_bits, load_config
            fhe_cfg = inject_n_bits(load_config(str(ROOT / "config/fhe.yaml")), int(inp[1:]))
            est = FHEModel("xgboost", cfg=str(ROOT / "config/models.yaml"), fhe_cfg=fhe_cfg).model
            est.fit(X_tr, y_tr)
            q_tr = est.quantize_input(X_tr).astype(float)
            q_te = est.quantize_input(X_te).astype(float)
            fits.append(check(est.sklearn_model, q_tr, q_te, y_te, eta))
            continue
        A_tr, A_te = X_tr, X_te
        if inp != "raw":
            # Concrete ML's unsigned uniform quantizer, fitted on the training range.
            top = 2 ** int(inp[1:]) - 1
            lo, hi = X_tr.min(0), X_tr.max(0)
            scale = np.where(hi > lo, (hi - lo) / top, 1.0)
            zp = np.round(-lo / scale)
            A_tr, A_te = (np.clip(np.rint(A / scale + zp), 0, top) for A in (X_tr, X_te))
        sk = xgboost.XGBClassifier(**hp).fit(A_tr, y_tr)
        fits.append(check(sk, A_tr, A_te, y_te, eta))
    return {"xgboost": xgboost.__version__, "n_train": len(y_tr), "openmp": openmp_libs(), "fits": fits}


def fmt_fit(f):
    flag = "ok    " if f["ok"] else "BROKEN"
    return (f"{flag} auc {f['auc']:.3f} root hess {f['tree0_root_hessian']:7.2f}/{f['tree0_expected']:7.2f}"
            f" err {f['max_rel_hessian_error']:.4f} leaf-bound trees {f['trees_over_leaf_bound'] or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--child", nargs=2, metavar=("IMPORT", "INPUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        imp, inp = args.child
        try:
            res = child(imp, inp)
        except ImportError as e:
            res = {"unavailable": f"{type(e).__name__}: {e}"}
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {e}"}
        print("RESULT " + json.dumps(res), flush=True)
        return

    venv = Path(sys.prefix).name.lstrip(".") or "python"
    out = ROOT / "results" / "diagnostics" / f"xgb_fit_integrity__{venv}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    meta, rows, libs = "", [], {}
    for imp in IMPORTS:
        for t in THREADS:
            for inp in INPUTS:
                if imp == "concrete-fit" and inp == "raw":
                    continue
                env = {**os.environ, **{v: str(t) for v in THREAD_VARS}}
                t0 = time.perf_counter()
                proc = subprocess.run([sys.executable, "-u", script, "--child", imp, inp],
                                      capture_output=True, text=True, env=env, cwd=ROOT)
                found = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
                res = json.loads(found[-1][7:]) if found else {
                    "error": f"exit {proc.returncode}: {(proc.stderr or proc.stdout).strip()[-300:]}"}
                tag = f"{imp:12s} threads {t:2d}  {inp:3s}"
                new = []
                if "fits" in res:
                    libs.setdefault(imp, res["openmp"])
                    meta = meta or f"xgboost {res['xgboost']}, n_train {res['n_train']}"
                    for i, f in enumerate(res["fits"], 1):
                        new.append(f"{tag}  fit {i}: {fmt_fit(f)}")
                        new += [f"{'':40s}{w}" for w in f["worst"]]
                else:
                    new.append(f"{tag}  {res.get('unavailable') or res.get('error')}")
                rows += new
                print("\n".join(new) + f"   ({time.perf_counter() - t0:.0f} s)", flush=True)
    tail = ["", "OpenMP runtimes loaded, by import variant:"]
    tail += [f"  {imp:12s} {', '.join(v) or '(none found)'}" for imp, v in libs.items()]
    head = [f"xgboost fit integrity, {DATASET}, interpreter {sys.executable}", meta, ""]
    out.write_text("\n".join(head + rows + tail) + "\n")
    print("\n".join(tail))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
