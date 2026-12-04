"""
random_forest_model.py — Random Forest quote classifier (Member 4, Chapters 3.9 / 4 / 5)

Follows Chapter 3, Section 3.9:
  * Feature group A (fare): quoted_amount, est_distance_km, rider_type,
    est_expected_fare, gap = quoted_amount - est_expected_fare
  * Feature group B (context): hour, day_type, claimed_new_price, payment_timing,
    matrix_posted, origin_stop_id, dest_stop_id
  * Never features: true_distance_km, correct_fare, raw GPS, label
  * 80/20 stratified split (seed 42), 5-fold stratified CV on the training part
  * Class weighting only if a class is below ~10% of trips
  * Baseline: rule-only classifier using Table 3.4 thresholds on est_expected_fare
  * Sensitivity: tolerance 0.25/0.50/1.00 x severe cutoff 2.00/2.50/3.00

Usage
-----
    python random_forest_model.py                       # simulated data
    python random_forest_model.py --data member3.csv    # Member 3's CSV
Outputs go to ./outputs/
"""

from __future__ import annotations

import argparse
import json
import os
import time
from decimal import Decimal

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from fare_engine import FareConfig, PassengerType, check_quote, correct_fare

LABELS = ["normal", "minor_overcharge", "severe_overcharge"]
SEED = 42

REQUIRED_COLUMNS = ["quoted_amount", "est_distance_km", "rider_type", "hour",
                    "day_type", "claimed_new_price", "payment_timing",
                    "matrix_posted", "origin_stop_id", "dest_stop_id", "label"]
# est_expected_fare is used if present, else computed from est_distance_km.
# true_distance_km is only needed for the threshold-sensitivity check.

GROUP_A = ["quoted_amount", "est_distance_km", "is_student", "est_expected_fare", "gap"]
GROUP_B = ["hour", "is_weekend", "claimed_new_price", "matrix_posted",
           "origin_idx", "dest_idx", "pay_before", "pay_during", "pay_after"]
FEATURE_SETS = {"A_fare_only": GROUP_A, "B_context_only": GROUP_B,
                "A+B_all": GROUP_A + GROUP_B}


def _rider(v) -> PassengerType:
    return PassengerType(str(v).strip().lower())


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing columns: {missing}")
    X = pd.DataFrame(index=df.index)
    X["quoted_amount"] = df["quoted_amount"].astype(float)
    X["est_distance_km"] = df["est_distance_km"].astype(float)
    X["is_student"] = df["rider_type"].map(
        lambda r: int(_rider(r) == PassengerType.STUDENT))
    if "est_expected_fare" in df.columns:
        X["est_expected_fare"] = df["est_expected_fare"].astype(float)
    else:
        X["est_expected_fare"] = [float(correct_fare(d, _rider(r)))
                                  for d, r in zip(df["est_distance_km"], df["rider_type"])]
    X["gap"] = X["quoted_amount"] - X["est_expected_fare"]
    X["hour"] = df["hour"].astype(int)
    X["is_weekend"] = (df["day_type"].astype(str).str.lower() != "weekday").astype(int)
    X["claimed_new_price"] = df["claimed_new_price"].astype(int)
    X["matrix_posted"] = df["matrix_posted"].astype(int)
    # S1..S7 -> 1..7 (stops are ordered along the route)
    X["origin_idx"] = df["origin_stop_id"].astype(str).str.lstrip("Ss").astype(int)
    X["dest_idx"] = df["dest_stop_id"].astype(str).str.lstrip("Ss").astype(int)
    pay = df["payment_timing"].astype(str).str.lower()
    for k in ("before", "during", "after"):
        X[f"pay_{k}"] = (pay == k).astype(int)
    return X[GROUP_A + GROUP_B]


def rule_baseline(df: pd.DataFrame, cfg: FareConfig | None = None) -> np.ndarray:
    """Rule-only: Table 3.4 thresholds applied to est_expected_fare."""
    cfg = cfg or FareConfig()
    out = []
    for d, q, r in zip(df["est_distance_km"], df["quoted_amount"], df["rider_type"]):
        out.append(check_quote(d, q, _rider(r), cfg).label.value)
    return np.array(out)


def make_model(weighted: bool) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200, max_depth=None, min_samples_leaf=2,
        class_weight="balanced" if weighted else None,
        random_state=SEED, n_jobs=-1)


def evaluate(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=LABELS,
                                                 zero_division=0)
    m = precision_recall_fscore_support(y_true, y_pred, labels=LABELS,
                                        average="macro", zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(m[0]), 4),
        "macro_recall": round(float(m[1]), 4),
        "macro_f1": round(float(m[2]), 4),
        "per_class": {lab: {"precision": round(float(p[i]), 4),
                            "recall": round(float(r[i]), 4),
                            "f1": round(float(f[i]), 4), "support": int(s[i])}
                      for i, lab in enumerate(LABELS)},
        "confusion_matrix": {"labels": LABELS,
                             "rows_true_cols_pred": confusion_matrix(
                                 y_true, y_pred, labels=LABELS).tolist()}}


def classify_quote(model, est_distance_km: float, quoted_amount: float,
                   rider_type: str = "student", hour: int = 12,
                   day_type: str = "weekday", claimed_new_price: int = 0,
                   payment_timing: str = "during", matrix_posted: int = 0,
                   origin_stop_id: str = "S1", dest_stop_id: str = "S7") -> dict:
    """Label one quote with a trained all-feature model. This is what the app calls."""
    row = pd.DataFrame([dict(
        quoted_amount=quoted_amount, est_distance_km=est_distance_km,
        rider_type=rider_type, hour=hour, day_type=day_type,
        claimed_new_price=claimed_new_price, payment_timing=payment_timing,
        matrix_posted=matrix_posted, origin_stop_id=origin_stop_id,
        dest_stop_id=dest_stop_id, label="normal")])    # label unused
    X = build_features(row)[model.feature_names_in_]
    pr = model.predict_proba(X)[0]
    k = int(np.argmax(pr))
    return {"label": model.classes_[k], "confidence": round(float(pr[k]), 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(model.classes_, pr)}}


def _fit_eval(X_tr, y_tr, X_te, y_te, weighted):
    m = make_model(weighted).fit(X_tr, y_tr)
    return m, m.predict(X_te)


def relabel(df: pd.DataFrame, cfg: FareConfig) -> np.ndarray:
    """Ground-truth labels from TRUE distance under different thresholds."""
    return np.array([check_quote(t, q, _rider(r), cfg).label.value
                     for t, q, r in zip(df["true_distance_km"], df["quoted_amount"],
                                        df["rider_type"])])


def sensitivity(df: pd.DataFrame) -> list[dict]:
    rows = []
    X = build_features(df)
    for tol in ("0.25", "0.50", "1.00"):
        for cut in ("2.00", "2.50", "3.00"):
            cfg = FareConfig(normal_tolerance=Decimal(tol), minor_max_over=Decimal(cut))
            y = relabel(df, cfg)
            counts = pd.Series(y).value_counts(normalize=True)
            weighted = bool(counts.min() < 0.10 or len(counts) < 3)
            idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.20,
                                              stratify=y, random_state=SEED)
            m, pred = _fit_eval(X.iloc[idx_tr], y[idx_tr], X.iloc[idx_te], y[idx_te], weighted)
            base = rule_baseline(df.iloc[idx_te], cfg)
            rows.append({"tolerance": float(tol), "severe_cutoff": float(cut),
                         "rf_accuracy": round(float(accuracy_score(y[idx_te], pred)), 4),
                         "rf_macro_f1": evaluate(y[idx_te], pred)["macro_f1"],
                         "baseline_accuracy": round(float(accuracy_score(y[idx_te], base)), 4),
                         "baseline_macro_f1": evaluate(y[idx_te], base)["macro_f1"]})
    return rows


def train_and_evaluate(df: pd.DataFrame, out_dir: str = "outputs",
                       run_sensitivity: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    X_all, y = build_features(df), df["label"].astype(str).values
    shares = pd.Series(y).value_counts(normalize=True)
    weighted = bool(shares.min() < 0.10)

    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.20,
                                      stratify=y, random_state=SEED)
    y_tr, y_te = y[idx_tr], y[idx_te]
    df_te = df.iloc[idx_te]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {
        "data_note": "SIMULATED data. Scores show the method works on a controlled "
                     "dataset, not real-world jeepney performance.",
        "n_trips": int(len(df)), "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)),
        "label_counts": {l: int((y == l).sum()) for l in LABELS},
        "label_share": {l: round(float((y == l).mean()), 4) for l in LABELS},
        "class_weighting_used": weighted,
        "feature_sets": {}}

    final_model, final_pred = None, None
    for name, cols in FEATURE_SETS.items():
        Xtr, Xte = X_all.iloc[idx_tr][cols], X_all.iloc[idx_te][cols]
        cv_f1 = cross_val_score(make_model(weighted), Xtr, y_tr, cv=cv, scoring="f1_macro")
        t0 = time.perf_counter()
        model = make_model(weighted).fit(Xtr, y_tr)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(Xte)
        pred_ms = (time.perf_counter() - t0) / len(Xte) * 1000
        results["feature_sets"][name] = {
            "n_features": len(cols),
            "cv_macro_f1_mean": round(float(cv_f1.mean()), 4),
            "cv_macro_f1_std": round(float(cv_f1.std()), 4),
            "test": evaluate(y_te, pred),
            "feature_importance": dict(sorted(
                ((c, round(float(i), 4)) for c, i in zip(cols, model.feature_importances_)),
                key=lambda kv: -kv[1])),
            "timing": {"train_seconds": round(train_s, 3),
                       "predict_ms_per_trip": round(pred_ms, 4)}}
        if name == "A+B_all":
            final_model, final_pred = model, pred

    y_base = rule_baseline(df_te)
    results["rule_baseline_test"] = evaluate(y_te, y_base)
    results["model_params"] = {k: v for k, v in final_model.get_params().items()
                               if k in ("n_estimators", "max_depth", "min_samples_leaf",
                                        "class_weight", "random_state")}

    # Where the baseline and RF disagree with the truth
    results["errors_test"] = {"rf_wrong": int((final_pred != y_te).sum()),
                              "baseline_wrong": int((y_base != y_te).sum())}

    if run_sensitivity and "true_distance_km" in df.columns:
        results["sensitivity"] = sensitivity(df)

    joblib.dump(final_model, os.path.join(out_dir, "rf_model.joblib"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    cm = results["feature_sets"]["A+B_all"]["test"]["confusion_matrix"]["rows_true_cols_pred"]
    pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                 columns=[f"pred_{l}" for l in LABELS]
                 ).to_csv(os.path.join(out_dir, "confusion_matrix_rf.csv"))
    preds = df_te.copy()
    preds["rf_pred"], preds["baseline_pred"] = final_pred, y_base
    preds.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    print(classification_report(y_te, final_pred, labels=LABELS, digits=4, zero_division=0))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the quote classifier")
    ap.add_argument("--data", help="CSV of trips (default: generate simulated data)")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--no-sensitivity", action="store_true")
    a = ap.parse_args()

    if a.data:
        data = pd.read_csv(a.data)
    else:
        from chapter3_simulator import build_dataset
        data, _ = build_dataset()

    r = train_and_evaluate(data, a.out, run_sensitivity=not a.no_sensitivity)
    print("Class shares:", r["label_share"], "| class weighting:", r["class_weighting_used"])
    print(f"{'model':<18}{'acc':>8}{'macroF1':>9}{'cvF1':>8}")
    for name, fs in r["feature_sets"].items():
        t = fs["test"]
        print(f"{name:<18}{t['accuracy']:>8}{t['macro_f1']:>9}{fs['cv_macro_f1_mean']:>8}")
    b = r["rule_baseline_test"]
    print(f"{'rule baseline':<18}{b['accuracy']:>8}{b['macro_f1']:>9}")
    print("Top features (A+B):", list(r["feature_sets"]["A+B_all"]["feature_importance"].items())[:5])
    print("Test errors:", r["errors_test"])
    print("Saved to", a.out)
