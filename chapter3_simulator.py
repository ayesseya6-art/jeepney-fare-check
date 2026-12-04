"""
chapter3_simulator.py — simulated trips + DBSCAN stops (Member 4's build of the
Chapter 3 spec, so the Random Forest has data in Chapter 3's columns).

Replace with Member 3's own generator output whenever it is ready; the Random
Forest only needs the columns in random_forest_model.REQUIRED_COLUMNS.

ALL DATA HERE IS SIMULATED. Route coordinates are PLACEHOLDERS (Table 3.2 says
"[from map]"); the route is a gently curved line so straight stop-to-stop
segments slightly underestimate road distance, as Section 3.8 describes.

Pipeline (Sections 3.4, 3.7, 3.8):
  1. generate trips with true chainages, GPS points, quotes, context
  2. DBSCAN (haversine) on all pickup + drop-off points, grid search by ARI
  3. stop centers, assignment of noise points within 2*eps, unmatched flagged
  4. stop-to-stop distance D(i,j) = sum of haversine between consecutive centers
  5. estimated fare, ground-truth label (from TRUE distance), CSV
Raw GPS points are NOT written to the output CSV (retention rule, Table 3.5).
"""

from __future__ import annotations

import argparse
import math
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

from fare_engine import PassengerType, check_quote, correct_fare

SEED = 42
EARTH_R_M = 6_371_000.0

# Table 3.2 (illustrative chainages, km)
CHAINAGE = [0.0, 1.4, 2.9, 4.2, 5.6, 6.9, 8.0]
STOP_IDS = [f"S{i + 1}" for i in range(len(CHAINAGE))]

# Placeholder origin (NOT a real survey point)
LAT0, LON0 = 14.0000, 121.0000

# Table 3.3
N_TRIPS = 3000
STUDENT_SHARE = 0.85
PICKUP_SIGMA_M, DROPOFF_SIGMA_M = 12.0, 30.0
P_HONEST = 0.45
P_ROUND_UP_HONEST = 0.50
OVER_STUDENT = ([20, 22, 25], [0.40, 0.35, 0.25])
OVER_REGULAR = ([24, 25, 28], [0.40, 0.35, 0.25])
P_NEWPRICE_OVER, P_NEWPRICE_HONEST = 0.70, 0.05
PAYMENT = (["before", "during", "after"], [0.40, 0.25, 0.35])
P_MATRIX = 0.60

# Not in Chapter 3 — my assumptions (listed in the report notes)
P_FULL_ROUTE = 0.40          # share of trips forced S1 -> S7 ("higher weight")
ALONG_SIGMA_KM = (0.015, 0.040)   # along-route scatter: pickup, drop-off

EPS_GRID_M = [25, 40, 50, 75, 100]
MIN_SAMPLES_GRID = [5, 10, 20]

OUTPUT_COLUMNS = [
    "trip_id", "timestamp", "day_type", "hour", "rider_type",
    "origin_stop_id", "dest_stop_id", "true_distance_km", "est_distance_km",
    "est_expected_fare", "correct_fare", "quoted_amount", "claimed_new_price",
    "payment_timing", "matrix_posted", "plate_synthetic", "label"]


# ---------- route geometry ----------

def _build_route(step_km: float = 0.001):
    """Curved route: heading wiggles with arc length. Returns arrays (s, x, y) in km."""
    s = np.arange(0, CHAINAGE[-1] + step_km, step_km)
    theta = 0.45 * np.sin(2 * np.pi * s / 5.0)
    x = np.concatenate([[0], np.cumsum(np.cos(theta[:-1]) * step_km)])
    y = np.concatenate([[0], np.cumsum(np.sin(theta[:-1]) * step_km)])
    return s, x, y


_S, _X, _Y = _build_route()


def chainage_to_xy_km(ch):
    return np.interp(ch, _S, _X), np.interp(ch, _S, _Y)


def xy_km_to_latlon(x_km, y_km):
    lat = LAT0 + y_km / 111.195
    lon = LON0 + x_km / (111.195 * math.cos(math.radians(LAT0)))
    return lat, lon


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dlmb = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * (EARTH_R_M / 1000) * math.asin(math.sqrt(a))


def _to_latlon_with_error(chainage, sigma_m, rng: np.random.Generator):
    x, y = chainage_to_xy_km(chainage)
    x = x + rng.normal(0, sigma_m / 1000, size=np.shape(x))
    y = y + rng.normal(0, sigma_m / 1000, size=np.shape(y))
    return xy_km_to_latlon(x, y)


# ---------- trip generation (Section 3.4.3) ----------

def _quote(correct: float, rider: str, rng: random.Random):
    """Returns (quoted_amount, was_honest)."""
    if rng.random() < P_HONEST:
        if rider == "student" and rng.random() < P_ROUND_UP_HONEST:
            return float(math.ceil(correct)), True
        return correct, True
    amounts, w = OVER_STUDENT if rider == "student" else OVER_REGULAR
    return float(rng.choices(amounts, weights=w)[0]), False


def generate_raw_trips(n: int = N_TRIPS, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    rows = []
    start = datetime(2026, 10, 5)  # a Monday, after the Sept 28 fare change
    for i in range(1, n + 1):
        # time + rider
        day = rng.randint(0, 27)
        ts = start + timedelta(days=day)
        weekend = ts.weekday() >= 5
        hour = rng.choices(range(5, 22),
                           weights=[2, 5, 9, 9, 5, 3, 3, 4, 5, 6, 8, 9, 6, 4, 3, 2, 1])[0]
        ts = ts.replace(hour=hour, minute=rng.randint(0, 59))
        rider = "student" if rng.random() < STUDENT_SHARE else "regular"

        # origin / destination (origin before destination)
        if rng.random() < P_FULL_ROUTE:
            o, d = 0, len(CHAINAGE) - 1
        else:
            o, d = sorted(rng.sample(range(len(CHAINAGE)), 2))

        # true positions: stop chainage + along-route offset
        c_o = max(0.0, CHAINAGE[o] + rng.gauss(0, ALONG_SIGMA_KM[0]))
        c_d = min(CHAINAGE[-1], CHAINAGE[d] + rng.gauss(0, ALONG_SIGMA_KM[1]))
        true_km = round(c_d - c_o, 4)

        correct = float(correct_fare(true_km, PassengerType(rider)))
        quoted, honest = _quote(correct, rider, rng)
        claimed = rng.random() < (P_NEWPRICE_HONEST if honest else P_NEWPRICE_OVER)

        plate = "".join(rng.choices("ABCDEFGHJKLMNPRSTUVWXYZ", k=3)) + \
                "".join(rng.choices("0123456789", k=4))
        rows.append(dict(
            trip_id=i, timestamp=ts, day_type="weekend" if weekend else "weekday",
            hour=hour, rider_type=rider, true_o=o, true_d=d,
            chain_o=c_o, chain_d=c_d, true_distance_km=true_km, correct_fare=correct,
            quoted_amount=quoted, claimed_new_price=int(claimed),
            payment_timing=rng.choices(*PAYMENT)[0],
            matrix_posted=int(rng.random() < P_MATRIX), plate_synthetic=plate))

    df = pd.DataFrame(rows)
    lat_o, lon_o = _to_latlon_with_error(df["chain_o"].values, PICKUP_SIGMA_M, nprng)
    lat_d, lon_d = _to_latlon_with_error(df["chain_d"].values, DROPOFF_SIGMA_M, nprng)
    df["pickup_lat"], df["pickup_lon"] = lat_o, lon_o
    df["dropoff_lat"], df["dropoff_lon"] = lat_d, lon_d
    return df


# ---------- DBSCAN stop detection (Section 3.7) ----------

def run_dbscan(points_latlon: np.ndarray, eps_m: float, min_samples: int) -> np.ndarray:
    db = DBSCAN(eps=eps_m / EARTH_R_M, min_samples=min_samples,
                metric="haversine", algorithm="ball_tree")
    return db.fit_predict(np.radians(points_latlon))


def select_dbscan_params(points: np.ndarray, true_stop: np.ndarray):
    """Grid search (Table 3.6). Returns (best_row, all_rows)."""
    results = []
    for eps in EPS_GRID_M:
        for ms in MIN_SAMPLES_GRID:
            lab = run_dbscan(points, eps, ms)
            n_clusters = len(set(lab)) - (1 if -1 in lab else 0)
            noise = float(np.mean(lab == -1))
            ari = adjusted_rand_score(true_stop, lab)
            results.append(dict(eps_m=eps, min_samples=ms, n_clusters=n_clusters,
                                noise_rate=round(noise, 4), ari=round(ari, 4)))
    ok = [r for r in results if r["n_clusters"] == len(CHAINAGE) and r["noise_rate"] <= 0.05]
    pool = ok if ok else results       # fall back (and say so) if nothing qualifies
    best = sorted(pool, key=lambda r: (-r["ari"], r["eps_m"]))[0]
    best = dict(best, met_selection_rule=bool(ok))
    return best, results


def build_stops(points: np.ndarray, labels: np.ndarray, true_stop: np.ndarray,
                eps_m: float):
    """Centers, cluster->stop id, final assignment of every point, unmatched mask."""
    cluster_ids = sorted(set(labels) - {-1})
    centers = {c: points[labels == c].mean(axis=0) for c in cluster_ids}
    # Name each cluster by its majority true stop (in the real app: nearest map landmark)
    name = {}
    for c in cluster_ids:
        vals, cnt = np.unique(true_stop[labels == c], return_counts=True)
        name[c] = int(vals[np.argmax(cnt)])
    stop_center = {}                       # stop index -> (lat, lon)
    for c in cluster_ids:
        stop_center.setdefault(name[c], centers[c])
    assigned = np.full(len(points), -1, dtype=int)
    for k, (pt, lab) in enumerate(zip(points, labels)):
        if lab != -1:
            assigned[k] = name[lab]
        else:
            dists = {s: haversine_km(pt[0], pt[1], *c) * 1000 for s, c in stop_center.items()}
            s_best = min(dists, key=dists.get)
            if dists[s_best] <= 2 * eps_m:
                assigned[k] = s_best
    return stop_center, assigned


def stop_pair_distances(stop_center: dict) -> dict:
    order = sorted(stop_center)
    out = {}
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            out[(a, b)] = sum(haversine_km(*stop_center[order[k]], *stop_center[order[k + 1]])
                              for k in range(a_i, order.index(b)))
    return out


# ---------- full dataset ----------

def build_dataset(n: int = N_TRIPS, seed: int = SEED):
    raw = generate_raw_trips(n, seed)
    pts = np.vstack([raw[["pickup_lat", "pickup_lon"]].values,
                     raw[["dropoff_lat", "dropoff_lon"]].values])
    # True stop of each point = nearest modeled stop to its true chainage (for ARI)
    ch = np.concatenate([raw["chain_o"].values, raw["chain_d"].values])
    true_stop = np.abs(ch[:, None] - np.array(CHAINAGE)[None, :]).argmin(axis=1)

    best, grid = select_dbscan_params(pts, true_stop)
    labels = run_dbscan(pts, best["eps_m"], best["min_samples"])
    stop_center, assigned = build_stops(pts, labels, true_stop, best["eps_m"])
    dist = stop_pair_distances(stop_center)

    o_assigned, d_assigned = assigned[:n], assigned[n:]
    df = raw.copy()
    df["origin_idx"], df["dest_idx"] = o_assigned, d_assigned
    unmatched = (o_assigned == -1) | (d_assigned == -1)
    bad_order = ~unmatched & (o_assigned >= d_assigned)
    keep = ~unmatched & ~bad_order
    df = df[keep].copy()

    df["origin_stop_id"] = [STOP_IDS[i] for i in df["origin_idx"]]
    df["dest_stop_id"] = [STOP_IDS[i] for i in df["dest_idx"]]
    df["est_distance_km"] = [round(dist[(a, b)], 4)
                             for a, b in zip(df["origin_idx"], df["dest_idx"])]
    df["est_expected_fare"] = [float(correct_fare(d, PassengerType(r)))
                               for d, r in zip(df["est_distance_km"], df["rider_type"])]
    df["label"] = [check_quote(t, q, PassengerType(r)).label.value
                   for t, q, r in zip(df["true_distance_km"], df["quoted_amount"],
                                      df["rider_type"])]
    df["timestamp"] = df["timestamp"].astype(str)
    out = df[OUTPUT_COLUMNS].reset_index(drop=True)   # raw GPS dropped here

    # DBSCAN evaluation (Section 3.7.5)
    centers_err_m = {}
    for s, (la, lo) in stop_center.items():
        tx, ty = chainage_to_xy_km(CHAINAGE[s])
        tla, tlo = xy_km_to_latlon(tx, ty)
        centers_err_m[STOP_IDS[s]] = round(haversine_km(la, lo, tla, tlo) * 1000, 1)
    est_err = out["est_distance_km"] - out["true_distance_km"]
    report = {
        "dbscan_selected": best,
        "dbscan_grid": grid,
        "n_clusters_found": len(stop_center),
        "noise_rate_selected": best["noise_rate"],
        "center_error_m": centers_err_m,
        "trips_generated": int(n),
        "trips_unmatched": int(unmatched.sum()),
        "trips_wrong_order": int(bad_order.sum()),
        "trips_kept": int(len(out)),
        "distance_error_km": {"mae": round(float(est_err.abs().mean()), 4),
                              "bias_est_minus_true": round(float(est_err.mean()), 4)},
        "stop_pair_distance_km": {f"{STOP_IDS[a]}-{STOP_IDS[b]}": round(v, 3)
                                  for (a, b), v in dist.items()},
        "label_counts": out["label"].value_counts().to_dict(),
        "data_note": "SIMULATED. Placeholder coordinates and assumed probabilities.",
    }
    return out, report


if __name__ == "__main__":
    import json
    ap = argparse.ArgumentParser(description="Generate simulated trips + DBSCAN stops")
    ap.add_argument("-n", type=int, default=N_TRIPS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="simulated_trips.csv")
    ap.add_argument("--report", default="outputs/dbscan_report.json")
    a = ap.parse_args()
    data, rep = build_dataset(a.n, a.seed)
    data.to_csv(a.out, index=False)
    import os
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    with open(a.report, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"Wrote {len(data)} trips to {a.out}")
    print("DBSCAN selected:", rep["dbscan_selected"])
    print("Clusters found:", rep["n_clusters_found"],
          "| unmatched:", rep["trips_unmatched"], "| wrong order:", rep["trips_wrong_order"])
    print("Distance error (km):", rep["distance_error_km"])
    print("Labels:", rep["label_counts"])
