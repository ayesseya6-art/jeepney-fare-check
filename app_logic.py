"""
app_logic.py — everything the demo app needs, with no Streamlit in it,
so it can be unit-tested (test_app_logic.py).

Uses:  fare_engine.py (correct fare), random_forest_model.py (verdict),
       outputs/dbscan_report.json (stop-to-stop distances from DBSCAN).
All data behind the model is SIMULATED.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

import joblib

from chapter3_simulator import CHAINAGE, STOP_IDS
from fare_engine import (DEFAULT_CONFIG, PassengerType, check_quote,
                         correct_fare, regular_fare)
from random_forest_model import classify_quote

# Table 3.2 descriptions (landmarks are placeholders until the group picks them)
STOP_NAMES = ["Bayan terminal", "Landmark 1", "Landmark 2", "Landmark 3",
              "Landmark 4", "Landmark 5", "LPU-C gate"]
STOP_OPTIONS = [f"{sid} – {name}" for sid, name in zip(STOP_IDS, STOP_NAMES)]

VERDICT_TEXT = {
    "normal": ("ok", "Fair price"),
    "minor_overcharge": ("warn", "Slightly over"),
    "severe_overcharge": ("bad", "Overcharged"),
}


def stop_index(option: str) -> int:
    """'S3 – Landmark 2' -> 2"""
    return STOP_IDS.index(option.split(" ")[0])


def load_pair_distances(report_path: str = "outputs/dbscan_report.json") -> dict:
    """Stop-to-stop distances (km) found by DBSCAN; falls back to Table 3.2 chainage."""
    try:
        with open(report_path, encoding="utf-8") as f:
            return json.load(f)["stop_pair_distance_km"]
    except (OSError, KeyError, ValueError):
        return {}


def pair_distance(a: int, b: int, dists: dict | None = None) -> float:
    lo, hi = sorted((a, b))
    if lo == hi:
        raise ValueError("Pickup and drop-off must be different stops")
    key = f"{STOP_IDS[lo]}-{STOP_IDS[hi]}"
    if dists and key in dists:
        return float(dists[key])
    return round(CHAINAGE[hi] - CHAINAGE[lo], 3)


def load_model(path: str = "outputs/rf_model.joblib"):
    """Load the trained Random Forest; train one first if the file is missing."""
    if not os.path.exists(path):
        from chapter3_simulator import build_dataset
        from random_forest_model import train_and_evaluate
        data, _ = build_dataset()
        train_and_evaluate(data, os.path.dirname(path) or "outputs",
                           run_sensitivity=False)
    return joblib.load(path)


@dataclass(frozen=True)
class FareAnswer:
    origin_id: str
    dest_id: str
    est_distance_km: float
    rider: str
    quoted: Decimal
    regular_fare: Decimal
    correct_fare: Decimal
    over: Decimal              # quoted - correct (negative = below the fare)
    label: str                 # Random Forest verdict
    confidence: float
    rule_label: str            # fare rule alone, for comparison
    proof: str
    when: datetime


def build_proof(distance_km: float, rider: PassengerType, cfg=DEFAULT_CONFIG) -> str:
    reg = regular_fare(distance_km, cfg)
    cor = correct_fare(distance_km, rider, cfg)
    extra = int((reg - cfg.base_fare) / cfg.per_km_rate)
    if extra == 0:
        text = f"{distance_km:.1f} km, within the first {cfg.base_km:g} km → ₱{reg:.2f}"
    else:
        billed = int(cfg.base_km) + extra
        text = (f"{distance_km:.1f} km (billed as {billed} km) → "
                f"₱{cfg.base_fare:.2f} + ₱{cfg.per_km_rate:.2f} × {extra} = ₱{reg:.2f}")
    if rider == PassengerType.STUDENT:
        pct = int(cfg.student_discount * 100)
        text += f" → {pct}% student discount, nearest ₱0.25 → ₱{cor:.2f}"
    return text


def analyze(model, origin: str, dest: str, rider: str, quoted: float,
            *, dists: dict | None = None, when: datetime | None = None,
            claimed_new_price: bool = False, matrix_posted: bool = False,
            payment_timing: str = "during") -> FareAnswer:
    a, b = stop_index(origin), stop_index(dest)
    lo, hi = sorted((a, b))
    d = pair_distance(a, b, dists)
    pt = PassengerType(rider.lower())
    when = when or datetime.now()
    q = Decimal(str(quoted)).quantize(Decimal("0.01"))

    chk = check_quote(d, q, pt)
    rf = classify_quote(
        model, d, float(q), rider_type=pt.value, hour=when.hour,
        day_type="weekend" if when.weekday() >= 5 else "weekday",
        claimed_new_price=int(claimed_new_price), payment_timing=payment_timing,
        matrix_posted=int(matrix_posted),
        origin_stop_id=STOP_IDS[lo], dest_stop_id=STOP_IDS[hi])
    return FareAnswer(
        origin_id=STOP_IDS[lo], dest_id=STOP_IDS[hi], est_distance_km=d,
        rider=pt.value, quoted=q, regular_fare=regular_fare(d),
        correct_fare=chk.correct_fare, over=chk.overcharge, label=rf["label"],
        confidence=rf["confidence"], rule_label=chk.label.value,
        proof=build_proof(d, pt), when=when)


def verdict_headline(ans: FareAnswer) -> tuple[str, str, str]:
    """(css class, headline, sub-line)"""
    css, word = VERDICT_TEXT[ans.label]
    if ans.label == "normal":
        sub = (f"₱{ans.quoted:.2f} is at or near the correct fare"
               if ans.over >= 0 else f"₱{ans.quoted:.2f} is below the correct fare")
        return css, word, sub
    return css, f"{word} by ₱{ans.over:.2f}", \
        f"They asked ₱{ans.quoted:.2f}; the correct fare is ₱{ans.correct_fare:.2f}"


def complaint_text(ans: FareAnswer, plate: str, matrix_photo: bool) -> str:
    """Draft only. The student reviews it and files it with LTFRB personally."""
    plate = plate.strip().upper() or "[type the plate number]"
    rider = "Student (20% discount, ID shown)" if ans.rider == "student" else "Regular"
    photo = ("Yes, attached" if matrix_photo
             else "No photo (a posted matrix may not have been available)")
    verdict = VERDICT_TEXT[ans.label][1].lower()
    return (
        "FARE COMPLAINT DRAFT (for review before filing with LTFRB)\n"
        "==========================================================\n"
        f"Date and time of ride : {ans.when:%Y-%m-%d %H:%M}\n"
        f"Route                 : {ans.origin_id} to {ans.dest_id} (Bayan to LPU-C corridor)\n"
        f"Estimated distance    : {ans.est_distance_km:.1f} km (stop-to-stop, from GPS stops)\n"
        f"Plate number          : {plate}\n"
        f"Passenger type        : {rider}\n"
        f"Amount quoted         : ₱{ans.quoted:.2f}\n"
        f"Computed fare         : ₱{ans.correct_fare:.2f}\n"
        f"Difference            : ₱{ans.over:.2f} above the computed fare\n"
        f"App result            : {verdict}\n"
        f"Photo of fare matrix  : {photo}\n\n"
        f"How the fare was computed: {ans.proof}\n\n"
        "Notes\n"
        "- The computed fare uses the LTFRB traditional-jeepney formula effective "
        "Sept 28, 2026 and the 20% student discount (RA 11314). Please verify it "
        "against the official LTFRB fare guide before filing.\n"
        "- This prototype was built on simulated data. It does not record drivers "
        "and does not send anything to LTFRB. Only the evidence above is included.\n"
    )
