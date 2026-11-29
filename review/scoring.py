"""Shared routing policy for future calibrated usability-model predictions.

The score is rounded probability of research usability, not percent error-free
samples or a physical RF measurement. This module does not train a model or
invent probabilities for unscored observations.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from numbers import Integral, Real
from typing import Literal

ScoreBand = Literal['questionable', 'unsure', 'good']


@dataclass(frozen=True)
class UsabilityScore:
    score: int
    band: ScoreBand


def band_for_score(score: int) -> ScoreBand:
    """Use the displayed integer score for routing, including both unsure boundaries."""
    if isinstance(score, bool) or not isinstance(score, Integral) or not 0 <= score <= 100:
        raise ValueError('Usability score must be an integer from 0 through 100')
    if score <= 39:
        return 'questionable'
    if score <= 60:
        return 'unsure'
    return 'good'


def from_probability(probability_usable: float) -> UsabilityScore:
    """Convert a calibrated P(usable) to a rounded 0–100 score and its routing band.

    The caller must validate/calibrate the model. Round half up before routing
    so a displayed score of 61 can never be assigned to the unsure band.
    """
    if (isinstance(probability_usable, bool) or not isinstance(probability_usable, Real)
            or not math.isfinite(probability_usable) or not 0 <= probability_usable <= 1):
        raise ValueError('Probability of usability must be a finite number from 0 through 1')
    score = int((Decimal(str(float(probability_usable))) * 100).quantize(Decimal('1'), rounding=ROUND_HALF_UP))
    return UsabilityScore(score=score, band=band_for_score(score))
