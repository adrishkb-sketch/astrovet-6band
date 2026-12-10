"""Unit tests for physics metrics and dynamic risk scorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from astrovet_6band.metrics import (
    compute_all_metrics,
    compute_blending_risk,
    compute_bp_rp_ruwe_risk,
    compute_dynamic_range_risk,
    compute_ir_confusion_risk,
    compute_morphology_risk,
    propagate_positions_deg,
)
from astrovet_6band.scorer import classify_reliability, score_candidates


def test_propagate_positions_backward() -> None:
    ra = np.array([180.0])
    dec = np.array([0.0])
    # +3600 mas/yr = +3.6 arcsec/yr; dt = -16 yr -> -57.6 arcsec = -0.016 deg
    pmra = np.array([3600.0])
    pmdec = np.array([-3600.0])
    new_ra, new_dec = propagate_positions_deg(ra, dec, pmra, pmdec, dt_yr=-16.0)
    expected_dra_deg = -(3.6 * 16.0) / 3600.0
    expected_ddec_deg = (3.6 * 16.0) / 3600.0
    assert np.isclose(new_ra[0], 180.0 + expected_dra_deg, atol=1e-6)
    assert np.isclose(new_dec[0], expected_ddec_deg, atol=1e-6)


def test_blending_risk_detects_pm_convergence() -> None:
    # Star 0 is stationary; Star 1 is 3.5" away at J2016.0 but moving toward Star 0
    # so at J2000.0 (dt=-16 yr) it is < 0.5" away!
    gaia_df = pd.DataFrame(
        {
            "source_id": ["100", "101"],
            "ra": [29.4200, 29.4200 + (3.5 / 3600.0) / np.cos(np.deg2rad(37.78))],
            "dec": [37.7800, 37.7800],
            "pmra": [0.0, 200.0],  # +200 mas/yr -> dt=-16 -> -3.2 arcsec shift -> 0.3" sep!
            "pmdec": [0.0, 0.0],
        }
    )
    risk, avail, min_sep = compute_blending_risk(
        gaia_df, gaia_df, ps1_catalog=None, twomass_catalog=None, enabled_surveys={"gaia"}
    )
    assert avail.all()
    assert min_sep[0] < 0.6
    assert risk[0] > 0.85


def test_morphology_risk_combines_ps1_wise_sdss() -> None:
    df = pd.DataFrame(
        {
            "dec": [37.78, 37.78, -45.0],
            "gMeanPSFMag": [16.0, 17.5, np.nan],
            "gMeanKronMag": [16.02, 16.9, np.nan],  # star 1 has |PSF-Kron|=0.6
            "rMeanPSFMag": [15.5, 17.0, np.nan],
            "rMeanKronMag": [15.51, 16.5, np.nan],
            "ps1_matched": [True, True, False],
            "ext_flg": [0, 2, np.nan],
            "allwise_matched": [True, True, False],
            "sdss_cl": [6, 3, np.nan],
            "sdss_matched": [True, True, False],
        }
    )
    risk, avail = compute_morphology_risk(df, {"ps1", "allwise", "sdss_galex"})
    assert avail[0] and avail[1]
    assert not avail[2]
    assert risk[0] < 0.05
    assert risk[1] > 0.90


def test_dynamic_range_and_bp_rp_ruwe_and_ir_flags() -> None:
    df = pd.DataFrame(
        {
            "phot_g_mean_mag": [11.0, 16.0, 20.5],
            "phot_g_mean_flux_over_error": [500.0, 300.0, 15.0],
            "phot_bp_mean_mag": [11.4, 16.4, 21.0],
            "phot_rp_mean_mag": [10.6, 15.6, 20.0],
            "phot_bp_rp_excess_factor": [1.18, 1.19, 1.75],
            "ruwe": [1.02, 1.01, 2.8],
            "Cflg": ["000", "000", "p0d"],
            "Qflg": ["AAA", "AAA", "DDE"],
            "twomass_matched": [True, True, True],
            "ccf": ["0000", "0000", "D000"],
            "allwise_matched": [True, True, True],
        }
    )
    dyn_r, _ = compute_dynamic_range_risk(df, {"gaia"})
    assert dyn_r[0] > 0.8  # bright saturation
    assert dyn_r[1] == 0.0  # nominal
    assert dyn_r[2] > 0.5  # faint floor

    bp_r, _, _ = compute_bp_rp_ruwe_risk(df, {"gaia"})
    assert bp_r[1] < 0.1
    assert bp_r[2] > 0.8

    ir_r, _ = compute_ir_confusion_risk(df, {"twomass", "allwise"})
    assert ir_r[0] == 0.0
    assert ir_r[2] >= 0.75


def test_dynamic_reweighting_and_scoring() -> None:
    df = pd.DataFrame(
        {
            "source_id": ["clean", "galaxy_artifact", "southern_clean"],
            "ra": [29.42, 29.43, 120.0],
            "dec": [37.78, 37.79, -55.0],
            "pmra": [1.0, 0.0, 2.0],
            "pmdec": [-1.0, 0.0, -2.0],
            "ruwe": [1.02, 2.5, 1.03],
            "phot_g_mean_mag": [15.8, 17.2, 16.0],
            "phot_g_mean_flux_over_error": [400.0, 120.0, 380.0],
            "phot_bp_mean_mag": [16.2, 17.8, 16.4],
            "phot_rp_mean_mag": [15.4, 16.8, 15.6],
            "phot_bp_rp_excess_factor": [1.19, 1.65, 1.19],
            "gMeanPSFMag": [16.1, 18.0, np.nan],
            "gMeanKronMag": [16.11, 17.2, np.nan],
            "rMeanPSFMag": [15.6, 17.4, np.nan],
            "rMeanKronMag": [15.61, 16.7, np.nan],
            "ps1_matched": [True, True, False],
            "ext_flg": [0, 3, 0],
            "allwise_matched": [True, True, True],
            "sdss_cl": [6, 3, np.nan],
            "sdss_matched": [True, True, False],
            "Cflg": ["000", "p00", "000"],
            "Qflg": ["AAA", "AAA", "AAA"],
            "twomass_matched": [True, True, True],
            "ccf": ["0000", "D000", "0000"],
        }
    )
    m_out = compute_all_metrics(df)
    scored = score_candidates(m_out.table)

    assert scored.loc[0, "vetting_label"] == "CLEAN_CANDIDATE"
    assert scored.loc[0, "reliability_score"] >= 0.75
    assert scored.loc[0, "primary_failure_mode"] == "None"

    assert scored.loc[1, "vetting_label"] == "ARTIFACT_REJECTED"
    assert scored.loc[1, "reliability_score"] < 0.45
    assert scored.loc[1, "primary_failure_mode"] != "None"

    # Southern clean star has PS1/SDSS out-of-footprint but should NOT be penalized
    assert scored.loc[2, "vetting_label"] == "CLEAN_CANDIDATE"
    assert scored.loc[2, "reliability_score"] >= 0.75
    assert classify_reliability(0.60) == "BORDERLINE_REVIEW"


def test_missing_gaia_counterpart_penalty_and_bright_ir_saturation() -> None:
    df = pd.DataFrame(
        {
            "source_id": ["Empty_Field", "Vega_Saturated"],
            "ra": [180.0, 279.2347],
            "dec": [60.0, 38.7837],
            "phot_g_mean_mag": [np.nan, np.nan],
            "Jmag": [np.nan, -0.18],
            "twomass_matched": [False, True],
            "W1mag": [np.nan, -2.03],
            "ccf": ["", "hh00"],
            "ext_flg": [np.nan, 0],
            "allwise_matched": [False, True],
        }
    )
    m_out = compute_all_metrics(df)
    scored = score_candidates(m_out.table, query_mode="csv", gaia_enabled=True)

    # Empty field missing Gaia cannot falsely score 1.000 CLEAN_CANDIDATE
    assert scored.loc[0, "vetting_label"] == "BORDERLINE_REVIEW"
    assert scored.loc[0, "reliability_score"] <= 0.50
    assert scored.loc[0, "unmatched_gaia_penalty"] == 0.50
    assert scored.loc[0, "primary_failure_mode"] == "Missing Gaia Counterpart / Saturation"

    # Vega saturated out of Gaia DR3 but bright in 2MASS/WISE -> ARTIFACT_REJECTED (Dynamic Range)
    assert scored.loc[1, "vetting_label"] == "ARTIFACT_REJECTED"
    assert scored.loc[1, "primary_failure_mode"] == "Dynamic Range"

