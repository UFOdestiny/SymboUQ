#!/usr/bin/env python3
"""Fit the SymboUQ DARC composer on target validation and score the test split."""

from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import roc_auc_score
from scipy.special import expit
from scipy.optimize import minimize

from config import CACHE_ROOT
from scripts.metrics import compute_all_metrics  # noqa: E402
from spatial_constraints.analysis import TRACE_FEATURE_NAMES  # noqa: E402

PARSE = TRACE_FEATURE_NAMES.index("parse_rate")
ENT = TRACE_FEATURE_NAMES.index("entailment_rate")
CON = TRACE_FEATURE_NAMES.index("contradiction_rate")

SUP = ["constraint_no_conflict", "Constraint-Only", "Neural-Seq", "Constraint", "UHead", "Factoscope", "MLP"]
BASE = ["Constraint-Rule", "CCP", "MCP", "Perplexity", "Token Entropy"]


def _load_report(p):
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    preds = d.get("predictions")
    if not preds:
        return None
    ids = np.array([x["sample_id"] for x in preds], int)
    lab = np.array([x["trace_label"] for x in preds], float)
    sc = np.array([x["trace_score"] for x in preds], float)
    o = np.argsort(ids)
    return ids[o], lab[o], sc[o]


def _load_baseline(combined_path, method):
    if not os.path.exists(combined_path):
        return None
    d = json.load(open(combined_path))
    report = d.get(method, d.get(method.lower().replace("-", "_").replace(" ", "_"), {}))
    if "predictions" not in report:
        return None
    preds = report["predictions"]
    ids = np.array([x["sample_id"] for x in preds], int)
    lab = np.array([x["trace_label"] for x in preds], float)
    sc = np.array([x["trace_score"] for x in preds], float)
    o = np.argsort(ids)
    return ids[o], lab[o], sc[o]


def load_trace_features(cache_dir, split, *, with_source_ids=False):
    chunks = sorted(glob.glob(os.path.join(cache_dir, split, "chunk_*.pt")))
    if not chunks:
        raise FileNotFoundError(f"No cache chunks in {cache_dir}/{split}")
    feats = []
    source_ids = []
    for c in chunks:
        for row in torch.load(c, map_location="cpu", weights_only=False):
            if with_source_ids:
                source_ids.append(row.get("sample_index"))
            tf = row.get("trace_constraint_features")
            feats.append(np.asarray(tf, float) if tf is not None else np.full(len(TRACE_FEATURE_NAMES), np.nan))
    features = np.stack(feats)
    return (features, source_ids) if with_source_ids else features


def fit_logreg(X, y, l2=1.0, iters=3000):
    """Minimize summed binary cross-entropy plus L2 on standardized features."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    design = np.column_stack([(X - mu) / sd, np.ones(len(X))])

    def objective(weights):
        logits = design @ weights
        loss = np.sum(np.logaddexp(0, logits) - y * logits)
        gradient = design.T @ (expit(logits) - y)
        gradient[:-1] += l2 * weights[:-1]
        return loss + 0.5 * l2 * (weights[:-1] @ weights[:-1]), gradient

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": iters})
    if not fit.success:
        raise RuntimeError(f"DARC fitting failed: {fit.message}")
    return {"w": fit.x, "mu": mu, "sd": sd}


def apply_logreg(fit, X):
    X = np.asarray(X, float)
    Xn = np.hstack([(X - fit["mu"]) / fit["sd"], np.ones((len(X), 1))])
    return expit(Xn @ fit["w"])


def auroc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan")


def _clip(p):
    return np.clip(p, 1e-6, 1 - 1e-6)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


# ----- post-hoc calibrators (fit on VALIDATION only, applied once to test) -----
def _fit_affine(p_val, y):
    """Fit a positive-slope affine logit map by ordinary validation Brier loss."""
    logits = _logit(p_val)
    offsets = np.linspace(-3.0, 3.0, 61)
    best_loss, best_parameters = np.inf, (1.0, 0.0)
    for slope in np.linspace(0.2, 3.0, 29):
        scores = expit(slope * logits[:, None] + offsets)
        losses = np.mean((scores - y[:, None]) ** 2, axis=0)
        index = np.argmin(losses)
        if losses[index] < best_loss:
            best_loss = losses[index]
            best_parameters = (slope, offsets[index])
    return ("affine", *best_parameters)


def _fit_temperature(p_val, y):
    z = _logit(p_val)
    best_T, best = 1.0, 1e18
    for T in np.concatenate([np.linspace(0.3, 3.0, 55), np.linspace(3.0, 8.0, 20)]):
        q = _clip(1 / (1 + np.exp(-z / T)))
        nll = -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        if nll < best:
            best, best_T = nll, T
    return ("temp", best_T)


def _beta_features(p):
    p = _clip(p)
    return np.column_stack([np.log(p), -np.log1p(-p), np.ones_like(p)])


def _fit_beta(p_val, y):
    features = _beta_features(p_val)

    def objective(weights):
        logits = features @ weights
        loss = np.mean(np.logaddexp(0, logits) - y * logits)
        gradient = features.T @ (expit(logits) - y) / len(y)
        return loss, gradient

    fit = minimize(
        objective, [1.0, 1.0, 0.0], jac=True, method="L-BFGS-B", bounds=[(1e-3, None), (1e-3, None), (None, None)]
    )
    return ("beta", *fit.x)


def _apply_calib(cal, p):
    if cal is None or cal[0] == "identity":
        return p
    if cal[0] == "temp":
        return expit(_logit(p) / cal[1])
    if cal[0] == "affine":
        return expit(cal[1] * _logit(p) + cal[2])
    if cal[0] == "beta":
        return expit(_beta_features(p) @ cal[1:])
    raise ValueError(f"Unknown calibrator: {cal[0]}")


def select_calibrator(p_val, y_val):
    """Select a monotone map by ordinary Brier loss on validation folds."""
    n = len(y_val)
    k = 5 if n >= 200 else 3
    idx = np.arange(n)
    folds = [idx[i::k] for i in range(k)]
    makers = {
        "identity": lambda pv, yv: ("identity",),
        "affine": _fit_affine,
        "temp": _fit_temperature,
        "beta": _fit_beta,
    }
    scores = {name: [] for name in makers}
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        if len(np.unique(y_val[tr])) < 2:
            continue
        for name, mk in makers.items():
            try:
                cal = mk(p_val[tr], y_val[tr])
                q = _apply_calib(cal, p_val[te])
                scores[name].append(np.mean((y_val[te] - q) ** 2))
            except (ValueError, FloatingPointError):
                scores[name].append(1e9)
    means = {n_: (np.mean(v) if v else 1e9) for n_, v in scores.items()}
    best = min(means, key=means.get)
    return makers[best](p_val, y_val), best


def _kfold_cv_auroc(Sv, yv, tfv, feature_design, l2, k):
    """Mean held-out AUROC over k val-internal folds for (feature_design, l2)."""
    n = len(yv)
    idx = np.arange(n)
    folds = [idx[i::k] for i in range(k)]
    aus = []
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        if len(np.unique(yv[tr])) < 2 or len(np.unique(yv[te])) < 2:
            continue
        Xtr, _ = build_matrix({kk: v[tr] for kk, v in Sv.items()}, tfv[tr], feature_design)
        fit = fit_logreg(Xtr, yv[tr], l2=l2)
        Xte, _ = build_matrix({kk: v[te] for kk, v in Sv.items()}, tfv[te], feature_design)
        aus.append(auroc(yv[te], apply_logreg(fit, Xte)))
    return float(np.mean(aus)) if aus else float("nan")


def collect_signals(R, tag, cname, split, sub):
    """Return dict signal_name -> (ids, labels, scores) aligned by sample_id."""
    if split == "test":
        edir = f"{R}/eval" if tag == "id" else f"{R}/eval_ood/{tag}"
        bpath = f"{edir}/baselines/combined_evaluation.json"
    else:
        edir = f"{R}/val_scores/{cname}"
        bpath = f"{R}/val_scores_baselines/{cname}/combined_evaluation.json"
    sigs = {}
    for h in SUP:
        r = _load_report(f"{edir}/{h}/evaluation_report.json")
        if r is None:
            # Previous checkpoints stored these two heads under project nicknames.
            old = h.lower().replace("-", "_")
            if h == "Constraint":
                old = "spatialmind"
            elif h == "Neural-Seq":
                old = "spatialmind_neural"
            r = _load_report(f"{edir}/{old}/evaluation_report.json")
        if r is not None:
            sigs[h] = r
    for b in BASE:
        r = _load_baseline(bpath, b)
        if r is not None:
            sigs[b] = r
    return sigs


def screened_names(validation_auroc):
    return sorted(name for name, score in validation_auroc.items() if abs(score - 0.5) >= 0.03)


def screen_signals(validation, test, labels):
    keep = screened_names({key: auroc(labels, score) for key, score in validation.items()})
    return ({key: validation[key] for key in keep}, {key: test[key] for key in keep})


def profile(tf):
    pi = np.nan_to_num(tf[:, PARSE], nan=0.0)
    decided = np.nan_to_num(tf[:, ENT], nan=0.0) + np.nan_to_num(tf[:, CON], nan=0.0)
    d = np.where(pi > 0, np.clip(decided, 0.0, 1.0), 0.0)
    return pi, d, pi * d


def build_matrix(sig_scores, tf, feature_design):
    """Build the three DARC designs from Eq. 8 of the paper.

    The Determinacy Profile is applicability metadata, never an independent
    reliability feature: it appears only in interactions with retained scores.
    """
    if feature_design not in ("h_score", "h_sym", "h_det"):
        raise ValueError(f"Unknown DARC feature design: {feature_design}")
    names = sorted(sig_scores.keys())
    cols = [sig_scores[n] for n in names]
    if feature_design in ("h_sym", "h_det"):
        pi, _, delta = profile(tf)
        for n in names:
            cols.append(sig_scores[n] * pi)
    if feature_design == "h_det":
        # d is the parsed-claim share with a definite (entailed or
        # contradicted) status. It excludes semantic unknowns and claims that
        # became non-evaluable after an earlier conflict.
        for n in names:
            cols.append(sig_scores[n] * delta)
    return np.column_stack(cols), names


def align(sigs, tf_full):
    """Intersect sample_ids across all signals; return aligned scores + labels + tf."""
    ids_sets = [set(v[0].tolist()) for v in sigs.values()]
    common = sorted(set.intersection(*ids_sets)) if ids_sets else []
    common = np.array(common, int)
    if not len(common):
        raise ValueError("Score reports have no samples in common")
    if common[0] < 0 or common[-1] >= len(tf_full):
        raise ValueError("Prediction IDs are outside the cache")
    y = None
    out = {}
    for n, (ids, lab, sc) in sigs.items():
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Duplicate sample ID in {n}")
        pos = {int(i): j for j, i in enumerate(ids)}
        idx = np.array([pos[i] for i in common])
        out[n] = sc[idx]
        if y is None:
            y = lab[idx]
        elif not np.array_equal(y, lab[idx]):
            raise ValueError(f"Conflicting correctness labels in {n}")
    tf = tf_full[common]
    return out, y, common, tf


_GRID = [(g, l2) for g in ("h_score", "h_sym", "h_det") for l2 in (1.0, 5.0, 20.0, 50.0, 100.0, 200.0)]


def fuse_one(R, cache_root, model, tag, cname, sub):
    if tag == "id":
        cache = f"{cache_root}/{sub}/StepGame/{model}"
    else:
        cache = f"{cache_root}/{sub}/{tag}/{model}"
    sv = collect_signals(R, tag, cname, "validation", sub)
    st = collect_signals(R, tag, cname, "test", sub)
    common_names = sorted(set(sv) & set(st))
    if len(common_names) < 2:
        return None
    sv = {k: sv[k] for k in common_names}
    st = {k: st[k] for k in common_names}
    tfv_full = load_trace_features(cache, "validation")
    tft_full, source_ids = load_trace_features(cache, "test", with_source_ids=True)
    Sv, yv, idv, tfv = align(sv, tfv_full)
    St, yt, idt, tft = align(st, tft_full)

    source_ids = [source_ids[i] for i in idt]
    base_test_all = {k: auroc(yt, v) for k, v in St.items()}
    # Degenerate validation (single class overall) => cannot fit or select a
    # combiner honestly. Fall back to the constraint scorer as a fixed prior
    # (validation-independent), which is the safest default under no signal.
    names = sorted(Sv.keys())
    if len(np.unique(yv)) < 2:
        fallback = "constraint_no_conflict" if "constraint_no_conflict" in St else names[0]
        fused = St[fallback]
        return {
            "auroc": auroc(yt, fused),
            "feature_design": f"fallback:{fallback}",
            "l2": 0.0,
            "n_signals": 1,
            "signals": [fallback],
            "yt": yt,
            "fused": fused,
            "ids": idt,
            "source_ids": source_ids,
            "base_test": base_test_all,
        }

    kept_val, kept_test = screen_signals(Sv, St, yv)
    if not kept_val:
        fb = max(names, key=lambda name: auroc(yv, Sv[name]))
        return {
            "auroc": auroc(yt, St[fb]),
            "feature_design": f"fallback:{fb}",
            "l2": 0.0,
            "n_signals": 1,
            "signals": [fb],
            "yt": yt,
            "fused": St[fb],
            "ids": idt,
            "source_ids": source_ids,
            "base_test": base_test_all,
        }
    Sv, St = kept_val, kept_test

    # select (feature_design, l2) by k-fold val-internal CV (lower variance than a single
    # even/odd split -> more stable routing on ~1000-sample val, tiny on babi).
    n = len(yv)
    kfold = 5 if n >= 200 else 3
    cands = []
    for feature_design, l2 in _GRID:
        a = _kfold_cv_auroc(Sv, yv, tfv, feature_design, l2, kfold)
        if not np.isnan(a):
            cands.append((a, feature_design, l2))
    if cands:
        top = max(c[0] for c in cands)
        tied = [c for c in cands if c[0] == top]
        feature_design, l2 = max(tied, key=lambda c: c[2])[1:]
    else:
        feature_design, l2 = "h_det", 20.0
    Xv, names = build_matrix(Sv, tfv, feature_design)
    Xt, _ = build_matrix(St, tft, feature_design)
    fit = fit_logreg(Xv, yv, l2=l2)
    p_val = apply_logreg(fit, Xv)
    fused = apply_logreg(fit, Xt)
    # Select a rank-preserving, validation-Brier calibrator by validation CV,
    # then fit once on all validation examples and apply once to test.
    cal, calname = select_calibrator(p_val, yv)
    fused = _apply_calib(cal, fused)
    return {
        "auroc": auroc(yt, fused),
        "feature_design": feature_design,
        "l2": l2,
        "calibrator": calname,
        "n_signals": len(Sv),
        "signals": sorted(Sv),
        "yt": yt,
        "fused": fused,
        "ids": idt,
        "source_ids": source_ids,
        "base_test": base_test_all,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", required=True)
    ap.add_argument("--cache_root", default=os.path.join(CACHE_ROOT, "cached_features"))
    ap.add_argument("--cache_subdir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--datasets", default="id:StepGame,spartqa:spartqa,SpaRTUN:SpaRTUN,SpaceNLI:SpaceNLI,SpaRP_PS3:SpaRP_PS3"
    )
    ap.add_argument("--out_subdir", default="DARC")
    args = ap.parse_args()
    pairs = [tuple(x.split(":")) for x in args.datasets.split(",")]
    print(f"{'dataset':12s}{'SymboUQ':>8s} {'design':>12s} {'l2':>6s}{'nSig':>5s}  best_base")
    res = {}
    for tag, cname in pairs:
        try:
            r = fuse_one(args.results_root, args.cache_root, args.model, tag, cname, args.cache_subdir)
        except Exception as e:
            print(f"{cname:12s}  (error: {e})")
            continue
        if r is None:
            print(f"{cname:12s}  (missing signals)")
            continue
        bb = max(r["base_test"], key=r["base_test"].get)
        print(
            f"{cname:12s}{r['auroc']:>8.3f} {r['feature_design']:>12s} {r['l2']:>6g}{r['n_signals']:>5}  {bb}={r['base_test'][bb]:.3f}"
        )
        res[cname] = r["auroc"]
        od = f"{args.results_root}/{args.out_subdir}/{tag}"
        os.makedirs(od, exist_ok=True)
        m = compute_all_metrics(r["yt"], r["fused"])
        json.dump(
            {
                "method_type": "DARC",
                "method": "SymboUQ",
                "base_model_name": args.model,
                "total_samples": len(r["ids"]),
                "feature_design": r["feature_design"],
                "l2": r["l2"],
                "calibrator": r.get("calibrator", "identity"),
                "n_signals": r["n_signals"],
                "signals": r["signals"],
                "overall_metrics": m,
                "predictions": [
                    {
                        "sample_id": int(r["ids"][i]),
                        "trace_label": int(r["yt"][i]),
                        "source_sample_id": r["source_ids"][i],
                        "trace_score": float(r["fused"][i]),
                    }
                    for i in range(len(r["yt"]))
                ],
            },
            open(f"{od}/evaluation_report.json", "w"),
            indent=2,
        )
    if len(res) != len(pairs):
        raise SystemExit("Missing DARC results for one or more requested datasets")
    if res:
        print(f"\nMEAN {np.mean(list(res.values())):.3f}  WORST {np.min(list(res.values())):.3f}")


if __name__ == "__main__":
    main()
