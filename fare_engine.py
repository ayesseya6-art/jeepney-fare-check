"""
fare_engine.py — LTFRB fare rule engine (Member 4)

Computes the correct traditional-jeepney fare for a trip distance, applies the
RA 11314 student discount, and compares a driver's quote against it.

Fare basis (from the project doc, effective Sept 28, 2026):
    - P14.00 for the first 4 km
    - P2.00 per succeeding km
    - Distance past 4 km rounded to the nearest whole km (Chapter 3, A2, [CONFIRM])
    - Students: 20% discount (RA 11314), rounded to the nearest P0.25
    - Labels (Chapter 3, Table 3.4): gap = quoted - correct;
      normal gap <= P0.50, minor <= P2.50, severe above

All money is handled with Decimal to avoid float rounding errors.
Every number lives in FareConfig so the group can change it in one place
once the official LTFRB 8 km row is checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP
from enum import Enum
import math


class PassengerType(str, Enum):
    REGULAR = "regular"
    STUDENT = "student"


class QuoteLabel(str, Enum):
    NORMAL = "normal"
    MINOR_OVERCHARGE = "minor_overcharge"
    SEVERE_OVERCHARGE = "severe_overcharge"


@dataclass(frozen=True)
class FareConfig:
    base_fare: Decimal = Decimal("14.00")        # first base_km kilometers
    base_km: float = 4.0
    per_km_rate: Decimal = Decimal("2.00")       # each succeeding km
    student_discount: Decimal = Decimal("0.20")  # RA 11314
    # How to treat a partial kilometer past the base distance.
    #   "round" -> nearest whole km (default, Chapter 3 assumption A2)
    #   "ceil"  -> 4.3 extra km is charged as 5 km
    partial_km_rule: str = "round"
    # Student fare rounding: "nearest_quarter" -> 17.60 becomes 17.50 (Chapter 3)
    #                        "ceil_peso" -> 17.60 becomes 18.00
    student_rounding: str = "nearest_quarter"
    # Label cutoffs on gap = quoted - correct (Chapter 3, Table 3.4)
    normal_tolerance: Decimal = Decimal("0.50")  # gap <= 0.50        -> normal
    minor_max_over: Decimal = Decimal("2.50")    # 0.50 < gap <= 2.50 -> minor
                                                 # gap > 2.50         -> severe

    def __post_init__(self):
        # Fail fast on a bad config instead of deep inside a fare calculation.
        if self.partial_km_rule not in ("ceil", "round"):
            raise ValueError(f"Unknown partial_km_rule: {self.partial_km_rule}")
        if self.student_rounding not in ("ceil_peso", "nearest_quarter"):
            raise ValueError(f"Unknown student_rounding: {self.student_rounding}")
        if self.base_fare <= 0:
            raise ValueError("base_fare must be greater than 0")
        if self.per_km_rate < 0 or self.base_km < 0:
            raise ValueError("per_km_rate and base_km cannot be negative")
        if not (0 <= self.student_discount < 1):
            raise ValueError("student_discount must be in [0, 1)")
        if self.normal_tolerance < 0:
            raise ValueError("normal_tolerance cannot be negative")
        if self.minor_max_over < self.normal_tolerance:
            raise ValueError("minor_max_over must be >= normal_tolerance")


DEFAULT_CONFIG = FareConfig()

# GPS jitter tolerance: 1e-6 km = 1 mm. Distances this close to a whole km
# are not charged an extra km.
KM_TOLERANCE = Decimal("1e-6")


def _to_finite_decimal(value, name: str) -> Decimal:
    """Convert to Decimal via str (avoids binary float drift) and reject NaN/inf."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    d = Decimal(str(value))
    if not d.is_finite():
        raise ValueError(f"{name} must be a finite number")
    return d


def _billable_extra_km(distance: Decimal, cfg: FareConfig) -> int:
    extra = distance - Decimal(str(cfg.base_km))
    if extra <= 0:
        return 0
    if cfg.partial_km_rule == "ceil":
        adjusted = max(Decimal("0"), extra - KM_TOLERANCE)
        return int(adjusted.to_integral_value(rounding=ROUND_CEILING))
    # "round" (validated in FareConfig)
    return int(extra.to_integral_value(rounding=ROUND_HALF_UP))


def _round_student(amount: Decimal, cfg: FareConfig) -> Decimal:
    if cfg.student_rounding == "ceil_peso":
        return amount.quantize(Decimal("1"), rounding=ROUND_CEILING).quantize(Decimal("0.01"))
    if cfg.student_rounding == "nearest_quarter":
        quarters = (amount / Decimal("0.25")).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
        return (quarters * Decimal("0.25")).quantize(Decimal("0.01"))
    raise ValueError(f"Unknown student_rounding: {cfg.student_rounding}")


def regular_fare(distance_km: float, cfg: FareConfig = DEFAULT_CONFIG) -> Decimal:
    """Regular (undiscounted) fare for a trip of distance_km."""
    distance = _to_finite_decimal(distance_km, "distance_km")
    if distance < 0:
        raise ValueError("distance_km cannot be negative")
    extra_km = _billable_extra_km(distance, cfg)
    return (cfg.base_fare + cfg.per_km_rate * extra_km).quantize(Decimal("0.01"))


def correct_fare(distance_km: float,
                 passenger: PassengerType = PassengerType.STUDENT,
                 cfg: FareConfig = DEFAULT_CONFIG) -> Decimal:
    """Correct fare for this passenger type."""
    fare = regular_fare(distance_km, cfg)
    if passenger == PassengerType.STUDENT:
        fare = _round_student(fare * (Decimal("1") - cfg.student_discount), cfg)
    return fare


@dataclass(frozen=True)
class QuoteCheck:
    distance_km: float
    passenger: PassengerType
    correct_fare: Decimal
    quoted_fare: Decimal
    overcharge: Decimal          # quoted - correct (negative = undercharged)
    overcharge_pct: Decimal      # overcharge as % of correct fare
    label: QuoteLabel


def label_quote(overcharge: Decimal, cfg: FareConfig = DEFAULT_CONFIG) -> QuoteLabel:
    """Rule-based label. Used to generate ground-truth labels for the Random Forest."""
    if overcharge <= cfg.normal_tolerance:
        return QuoteLabel.NORMAL
    if overcharge <= cfg.minor_max_over:
        return QuoteLabel.MINOR_OVERCHARGE
    return QuoteLabel.SEVERE_OVERCHARGE


def check_quote(distance_km: float,
                quoted: float | str | Decimal,
                passenger: PassengerType = PassengerType.STUDENT,
                cfg: FareConfig = DEFAULT_CONFIG) -> QuoteCheck:
    """Compare a driver's quote with the correct fare."""
    quoted_d = _to_finite_decimal(quoted, "quoted").quantize(Decimal("0.01"))
    if quoted_d < 0:
        raise ValueError("quoted fare cannot be negative")
    correct = correct_fare(distance_km, passenger, cfg)
    over = (quoted_d - correct).quantize(Decimal("0.01"))
    # correct is always > 0 because FareConfig requires base_fare > 0
    pct = (over / correct * 100).quantize(Decimal("0.01"))
    return QuoteCheck(distance_km, passenger, correct, quoted_d, over, pct,
                      label_quote(over, cfg))


if __name__ == "__main__":
    print("Bayan -> LPU-C, 8 km")
    print(f"  Regular fare: P{regular_fare(8)}")
    print(f"  Student fare: P{correct_fare(8)}")
    for q in (18, 20, 22, 25):
        r = check_quote(8, q)
        print(f"  Quote P{q}: over by P{r.overcharge} ({r.overcharge_pct}%) -> {r.label.value}")
