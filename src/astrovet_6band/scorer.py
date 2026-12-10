"""Dynamic risk-score aggregation and vetting label calibration."""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from .config import (
    BORDERLINE_THRESHOLD,
    CLEAN_THRESHOLD,
    DEFAULT_RISK_WEIGHTS,
    FAILURE_MODE_LABELS,
    RISK_METRIC_KEYS,
)

_AVAIL_COLS: dict[str, str] = {
    "blending_risk": "blending_avail",
    "morphology_risk": "morphology_avail",
    "dynamic_range_risk": "dynamic_range_avail",
    "bp_rp_ruwe_risk": "bp_rp_ruwe_avail",
    "ir_confusion_risk": "ir_confusion_avail",
}


def classify_reliability(score: float) -> str:
    """Map reliability score in [0, 1] to vetting label."""
    if score >= CLEAN_THRESHOLD:
        return "CLEAN_CANDIDATE"
    if score >= BORDERLINE_THRESHOLD:
        return "BORDERLINE_REVIEW"
    return "ARTIFACT_REJECTED"


def score_candidates(
    metrics_df: pd.DataFrame,
    weights: Mapping[str, float] | None = None,
    query_mode: str = "field",
    gaia_enabled: bool = True,
) -> pd.DataFrame:
    """Combine the 5 risk metrics with dynamic footprint/survey re-weighting.

    Produces:
    - ``contamination_prob`` in ``[0, 1]``
    - ``reliability_score = 1 - contamination_prob``
    - ``unmatched_gaia_penalty`` when Gaia is enabled but ``phot_g_mean_mag`` is missing
    - ``vetting_label`` (``CLEAN_CANDIDATE``, ``BORDERLINE_REVIEW``, ``ARTIFACT_REJECTED``)
    - ``primary_failure_mode`` naming the dominant contamination driver for flagged stars
    """
    w_map = dict(weights or DEFAULT_RISK_WEIGHTS)
    out = metrics_df.copy()
    n = len(out)
    if n == 0:
        out["unmatched_gaia_penalty"] = pd.Series(dtype=float)
        out["contamination_prob"] = pd.Series(dtype=float)
        out["reliability_score"] = pd.Series(dtype=float)
        out["vetting_label"] = pd.Series(dtype=str)
        out["primary_failure_mode"] = pd.Series(dtype=str)
        return out

    risk_cols = list(RISK_METRIC_KEYS)
    risk_mat = np.column_stack(
        [pd.to_numeric(out[c], errors="coerce").fillna(0.0).to_numpy(dtype=float) for c in risk_cols]
    )
    avail_mat = np.column_stack(
        [
            out[_AVAIL_COLS[c]].to_numpy(dtype=bool)
            if _AVAIL_COLS[c] in out.columns
            else np.ones(n, dtype=bool)
            for c in risk_cols
        ]
    )
    weight_vec = np.array([float(w_map.get(c, 0.2)) for c in risk_cols], dtype=float)

    # Dynamic re-weighting across active (enabled + in-footprint + matched) checks
    active_weights = np.where(avail_mat, weight_vec[None, :], 0.0)
    weight_sum = np.sum(active_weights, axis=1)

    g_mag = (
        pd.to_numeric(out["phot_g_mean_mag"], errors="coerce").to_numpy(dtype=float)
        if "phot_g_mean_mag" in out.columns
        else np.full(n, np.nan, dtype=float)
    )
    missing_gaia = gaia_enabled & (~np.isfinite(g_mag))

    contam = np.zeros(n, dtype=float)
    gaia_penalties = np.zeros(n, dtype=float)
    labels: list[str] = []
    failure_modes: list[str] = []

    for i in range(n):
        w_sum = weight_sum[i]
        if w_sum <= 0.0:
            p_contam = 0.0
            top_key = "blending_risk"
            max_r = 0.0
        else:
            norm_w = active_weights[i] / w_sum
            r_row = np.where(avail_mat[i], risk_mat[i], 0.0)
            r_mean = float(np.dot(norm_w, r_row))
            max_idx = int(np.argmax(r_row))
            max_r = float(r_row[max_idx])
            top_key = risk_cols[max_idx]
            # Blend weighted mean with worst active failure mode so a single severe
            # artifact (e.g. RUWE=5 or 0.5" blend) cannot be diluted into CLEAN.
            p_contam = float(np.clip(0.38 * r_mean + 0.62 * max_r, 0.0, 1.0))

        penalty = 0.0
        missing_gaia_driven = False
        if missing_gaia[i] and (query_mode == "csv" or w_sum <= 0.0 or p_contam < 0.50):
            penalty = 0.50
            if p_contam < 0.50:
                p_contam = 0.50
                missing_gaia_driven = True
            elif p_contam < 0.55 and max_r < 0.50:
                missing_gaia_driven = True

        rel = float(np.clip(1.0 - p_contam, 0.0, 1.0))
        lbl = classify_reliability(rel)
        gaia_penalties[i] = penalty
        contam[i] = round(p_contam, 4)
        labels.append(lbl)

        if missing_gaia_driven:
            failure_modes.append("Missing Gaia Counterpart / Saturation")
        elif lbl == "CLEAN_CANDIDATE" and max_r < 0.25:
            failure_modes.append("None")
        else:
            failure_modes.append(FAILURE_MODE_LABELS[top_key])

    out["unmatched_gaia_penalty"] = gaia_penalties
    out["contamination_prob"] = contam
    out["reliability_score"] = np.round(1.0 - contam, 4)
    out["vetting_label"] = labels
    out["primary_failure_mode"] = failure_modes
    return out

