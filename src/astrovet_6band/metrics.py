"""Physics-aware contamination metrics across 6 astronomical surveys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .config import PS1_MIN_DEC_DEG, SDSS_MIN_DEC_DEG

_MAS_TO_RAD = np.pi / (180.0 * 3_600_000.0)
_RAD_TO_ARCSEC = 180.0 * 3600.0 / np.pi
_ARCSEC_TO_RAD = 1.0 / _RAD_TO_ARCSEC


def _num_col(df: pd.DataFrame, col: str) -> np.ndarray:
    """Return a numeric float64 numpy array for ``col``, or NaNs if absent."""
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)


def _bool_col(df: pd.DataFrame, col: str) -> np.ndarray:
    """Return a boolean numpy array for ``col``, or False if absent."""
    if col not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return df[col].fillna(False).to_numpy(dtype=bool)


@dataclass(frozen=True)
class MetricsOutput:
    """Container for per-source risk metrics and diagnostic auxiliary columns."""

    table: pd.DataFrame


def propagate_positions_deg(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    pmra_mas_yr: np.ndarray,
    pmdec_mas_yr: np.ndarray,
    dt_yr: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate ICRS coordinates on the unit sphere by ``dt_yr`` years.

    Parameters
    ----------
    ra_deg, dec_deg:
        Epoch J2016.0 positions in degrees.
    pmra_mas_yr, pmdec_mas_yr:
        Proper motions in mas/yr (``pmra`` includes ``cos(dec)`` factor).
        Non-finite values are treated as 0.0 mas/yr.
    dt_yr:
        Time baseline in years (negative to propagate backward from J2016.0).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Propagated ``(ra_deg, dec_deg)`` arrays.
    """
    ra_rad = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec_rad = np.deg2rad(np.asarray(dec_deg, dtype=float))
    pmra = np.where(np.isfinite(pmra_mas_yr), pmra_mas_yr, 0.0)
    pmdec = np.where(np.isfinite(pmdec_mas_yr), pmdec_mas_yr, 0.0)

    if abs(dt_yr) < 1e-9:
        return np.mod(np.rad2deg(ra_rad), 360.0), np.rad2deg(dec_rad)

    cos_dec = np.cos(dec_rad)
    sin_dec = np.sin(dec_rad)
    cos_ra = np.cos(ra_rad)
    sin_ra = np.sin(ra_rad)

    # Tangent unit vectors on the celestial sphere
    r0_x = cos_dec * cos_ra
    r0_y = cos_dec * sin_ra
    r0_z = sin_dec

    e_ra_x = -sin_ra
    e_ra_y = cos_ra
    e_ra_z = np.zeros_like(ra_rad)

    e_dec_x = -sin_dec * cos_ra
    e_dec_y = -sin_dec * sin_ra
    e_dec_z = cos_dec

    d_ra = pmra * dt_yr * _MAS_TO_RAD
    d_dec = pmdec * dt_yr * _MAS_TO_RAD

    rx = r0_x + d_ra * e_ra_x + d_dec * e_dec_x
    ry = r0_y + d_ra * e_ra_y + d_dec * e_dec_y
    rz = r0_z + d_ra * e_ra_z + d_dec * e_dec_z

    norm = np.sqrt(rx * rx + ry * ry + rz * rz)
    norm = np.where(norm > 0.0, norm, 1.0)
    rx /= norm
    ry /= norm
    rz = np.clip(rz / norm, -1.0, 1.0)

    new_dec = np.arcsin(rz)
    new_ra = np.mod(np.arctan2(ry, rx), 2.0 * np.pi)
    return np.rad2deg(new_ra), np.rad2deg(new_dec)


def _nearest_neighbor_arcsec(
    query_ra: np.ndarray,
    query_dec: np.ndarray,
    ref_ra: np.ndarray,
    ref_dec: np.ndarray,
    kth: int = 1,
) -> np.ndarray:
    """Compute angular separation (arcsec) to the k-th nearest reference object."""
    n_query = len(query_ra)
    out = np.full(n_query, np.inf, dtype=float)
    valid_ref = np.isfinite(ref_ra) & np.isfinite(ref_dec)
    if np.sum(valid_ref) < kth or n_query == 0:
        return out

    ref_coords = np.deg2rad(np.column_stack([ref_dec[valid_ref], ref_ra[valid_ref]]))
    tree = BallTree(ref_coords, metric="haversine")

    valid_q = np.isfinite(query_ra) & np.isfinite(query_dec)
    if not np.any(valid_q):
        return out

    q_coords = np.deg2rad(np.column_stack([query_dec[valid_q], query_ra[valid_q]]))
    dists, _ = tree.query(q_coords, k=kth)
    out[valid_q] = dists[:, kth - 1] * _RAD_TO_ARCSEC
    return out


def compute_blending_risk(
    df: pd.DataFrame,
    gaia_ref: pd.DataFrame | None,
    ps1_catalog: pd.DataFrame | None,
    twomass_catalog: pd.DataFrame | None,
    enabled_surveys: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Multi-Epoch Proper-Motion Blending Index (metric 1).

    Propagates Gaia J2016.0 positions backward to J2012.0 (PS1, dt=-4 yr) and
    J2000.0 (2MASS, dt=-16 yr) using ``pmra`` and ``pmdec``, then measures the
    tightest 2nd-nearest-neighbor angular crowding across epochs.
    """
    n = len(df)
    ra_raw = _num_col(df, "ra")
    dec_raw = _num_col(df, "dec")
    gaia_ra = _num_col(df, "gaia_j2016_ra")
    gaia_dec = _num_col(df, "gaia_j2016_dec")
    ra = np.where(np.isfinite(gaia_ra), gaia_ra, ra_raw)
    dec = np.where(np.isfinite(gaia_dec), gaia_dec, dec_raw)
    pmra = _num_col(df, "pmra")
    pmdec = _num_col(df, "pmdec")

    min_sep = np.full(n, np.inf, dtype=float)
    risk = np.zeros(n, dtype=float)

    # 1. Gaia internal neighbor crowding at J2016.0, J2012.0, and J2000.0
    if "gaia" in enabled_surveys and gaia_ref is not None and len(gaia_ref) >= 2:
        ref_ra = _num_col(gaia_ref, "ra")
        ref_dec = _num_col(gaia_ref, "dec")
        ref_pmra = _num_col(gaia_ref, "pmra")
        ref_pmdec = _num_col(gaia_ref, "pmdec")

        for dt_yr in (0.0, -4.0, -16.0):
            q_ra_ep, q_dec_ep = propagate_positions_deg(ra, dec, pmra, pmdec, dt_yr)
            r_ra_ep, r_dec_ep = propagate_positions_deg(ref_ra, ref_dec, ref_pmra, ref_pmdec, dt_yr)
            # 2nd nearest neighbor in Gaia reference includes self (dist ~ 0) at k=1
            sep_2nd = _nearest_neighbor_arcsec(q_ra_ep, q_dec_ep, r_ra_ep, r_dec_ep, kth=2)
            # Guard against duplicate rows at dist=0 when target table is subset of ref
            sep_self = _nearest_neighbor_arcsec(q_ra_ep, q_dec_ep, r_ra_ep, r_dec_ep, kth=1)
            # If k=1 is > 0.1 arcsec, target itself was not in gaia_ref, so k=1 is nearest neighbor
            effective_sep = np.where(sep_self <= 0.1, sep_2nd, sep_self)
            min_sep = np.minimum(min_sep, effective_sep)
            # Gaia PSF/window conflict scale (~0.7" severe, ~2.5" mild)
            gaia_ep_risk = np.clip((3.0 - effective_sep) / 2.3, 0.0, 1.0) ** 1.3
            risk = np.maximum(risk, gaia_ep_risk)

    # 2. Pan-STARRS1 J2012.0 2nd-nearest-neighbor crowding
    if "ps1" in enabled_surveys and ps1_catalog is not None and len(ps1_catalog) >= 2:
        ps1_ra = pd.to_numeric(ps1_catalog["raMean"], errors="coerce").to_numpy(dtype=float)
        ps1_dec = pd.to_numeric(ps1_catalog["decMean"], errors="coerce").to_numpy(dtype=float)
        q_ra_12, q_dec_12 = propagate_positions_deg(ra, dec, pmra, pmdec, -4.0)
        d1 = _nearest_neighbor_arcsec(q_ra_12, q_dec_12, ps1_ra, ps1_dec, kth=1)
        d2 = _nearest_neighbor_arcsec(q_ra_12, q_dec_12, ps1_ra, ps1_dec, kth=2)
        # If matched within 1.5", d2 is the closest contaminating neighbor; otherwise d1 is closest
        ps1_crowd = np.where(d1 <= 1.5, d2, d1)
        in_ps1 = np.isfinite(dec) & (dec >= PS1_MIN_DEC_DEG)
        min_sep = np.where(in_ps1, np.minimum(min_sep, ps1_crowd), min_sep)
        ps1_risk = np.where(in_ps1, np.clip((3.2 - ps1_crowd) / 2.2, 0.0, 1.0) ** 1.25, 0.0)
        risk = np.maximum(risk, ps1_risk)

    # 3. 2MASS J2000.0 2nd-nearest-neighbor crowding (wider PSF ~2.5-3.0")
    if "twomass" in enabled_surveys and twomass_catalog is not None and len(twomass_catalog) >= 2:
        tm_ra = pd.to_numeric(twomass_catalog["RAJ2000"], errors="coerce").to_numpy(dtype=float)
        tm_dec = pd.to_numeric(twomass_catalog["DEJ2000"], errors="coerce").to_numpy(dtype=float)
        q_ra_00, q_dec_00 = propagate_positions_deg(ra, dec, pmra, pmdec, -16.0)
        d1 = _nearest_neighbor_arcsec(q_ra_00, q_dec_00, tm_ra, tm_dec, kth=1)
        d2 = _nearest_neighbor_arcsec(q_ra_00, q_dec_00, tm_ra, tm_dec, kth=2)
        tm_crowd = np.where(d1 <= 2.5, d2, d1)
        min_sep = np.minimum(min_sep, tm_crowd)
        tm_risk = np.clip((5.0 - tm_crowd) / 3.2, 0.0, 1.0) ** 1.3
        risk = np.maximum(risk, tm_risk)

    available = np.ones(n, dtype=bool)
    min_sep_clean = np.where(np.isfinite(min_sep), min_sep, np.nan)
    return np.clip(risk, 0.0, 1.0), available, min_sep_clean


def compute_morphology_risk(
    df: pd.DataFrame,
    enabled_surveys: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute PSF-vs-Aperture & Extended-Source Morphology Risk (metric 2).

    Combines Pan-STARRS1 ``|PSFMag - KronMag|`` in g and r bands, AllWISE
    ``ext_flg``, and SDSS morphological class ``cl`` (3=galaxy, 6=star).
    """
    n = len(df)
    dec = _num_col(df, "dec")

    sub_risks: list[np.ndarray] = []
    sub_avail: list[np.ndarray] = []

    if "ps1" in enabled_surveys:
        g_psf = _num_col(df, "gMeanPSFMag")
        g_kron = _num_col(df, "gMeanKronMag")
        r_psf = _num_col(df, "rMeanPSFMag")
        r_kron = _num_col(df, "rMeanKronMag")
        ps1_matched = _bool_col(df, "ps1_matched")
        in_fp = np.isfinite(dec) & (dec >= PS1_MIN_DEC_DEG)

        dg = np.abs(g_psf - g_kron)
        dr = np.abs(r_psf - r_kron)
        # Use mean of available PSF-Kron residuals (less sensitive to single-band faint noise)
        both_nan = (~np.isfinite(dg)) & (~np.isfinite(dr))
        both_ok = np.isfinite(dg) & np.isfinite(dr)
        d_morph = np.where(
            both_ok,
            0.5 * (dg + dr),
            np.where(np.isfinite(dg), dg, np.where(np.isfinite(dr), dr, np.nan)),
        )
        # Clean point sources typically have |PSF - Kron| < 0.10 mag; > 0.30 mag is extended/blended
        ps1_r = np.where(np.isfinite(d_morph), np.clip((d_morph - 0.10) / 0.25, 0.0, 1.0), 0.0)
        ps1_ok = in_fp & ps1_matched & (~both_nan)
        sub_risks.append(ps1_r)
        sub_avail.append(ps1_ok)

    if "allwise" in enabled_surveys:
        ext_flg = _num_col(df, "ext_flg")
        wise_matched = _bool_col(df, "allwise_matched")
        wise_r = np.where(
            ext_flg >= 2,
            0.95,
            np.where(ext_flg == 1, 0.55, 0.0),
        )
        wise_ok = wise_matched & np.isfinite(ext_flg)
        sub_risks.append(wise_r)
        sub_avail.append(wise_ok)

    if "sdss_galex" in enabled_surveys:
        sdss_cl = _num_col(df, "sdss_cl")
        sdss_matched = _bool_col(df, "sdss_matched")
        in_sdss = np.isfinite(dec) & (dec >= SDSS_MIN_DEC_DEG)
        # SDSS type: 6 = STAR, 3 = GALAXY
        sdss_r = np.where(sdss_cl == 3, 0.95, np.where(sdss_cl == 6, 0.0, 0.25))
        sdss_ok = in_sdss & sdss_matched & np.isfinite(sdss_cl)
        sub_risks.append(sdss_r)
        sub_avail.append(sdss_ok)

    if not sub_risks:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)

    risk_mat = np.column_stack(sub_risks)
    avail_mat = np.column_stack(sub_avail)
    any_avail = np.any(avail_mat, axis=1)

    # Combine available morphology signals without diluting confirmed extended-source flags
    masked_risk = np.where(avail_mat, risk_mat, 0.0)
    max_r = np.max(masked_risk, axis=1)
    mean_r = np.divide(
        np.sum(masked_risk, axis=1),
        np.maximum(np.sum(avail_mat, axis=1), 1),
    )
    combined = np.where(
        any_avail,
        np.where(max_r >= 0.85, 0.85 * max_r + 0.15 * mean_r, 0.65 * max_r + 0.35 * mean_r),
        0.0,
    )
    return np.clip(combined, 0.0, 1.0), any_avail


def compute_dynamic_range_risk(
    df: pd.DataFrame,
    enabled_surveys: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Dynamic Range & Saturation Roll-off Risk (metric 3).

    Flags Gaia bright-end saturation (``G < 13.5``) and faint sky-noise floor
    (``G > 19.5``), modulated by Gaia ``phot_g_mean_flux_over_error`` and ZTF
    saturation/noise when Gaia is unavailable.
    """
    n = len(df)
    if "gaia" in enabled_surveys:
        g_mag = _num_col(df, "phot_g_mean_mag")
        g_snr = _num_col(df, "phot_g_mean_flux_over_error")

        bright_risk = np.where(
            np.isfinite(g_mag) & (g_mag < 13.5),
            np.clip((13.5 - g_mag) / 3.0, 0.25, 1.0),
            0.0,
        )
        faint_risk = np.where(
            np.isfinite(g_mag) & (g_mag > 19.5),
            np.clip((g_mag - 19.5) / 1.8, 0.25, 1.0),
            0.0,
        )
        snr_risk = np.where(
            np.isfinite(g_snr) & (g_snr < 50.0),
            np.clip((50.0 - g_snr) / 45.0, 0.0, 0.85),
            0.0,
        )
        risk = np.maximum(bright_risk, np.maximum(faint_risk, 0.6 * snr_risk))
        avail = np.isfinite(g_mag)

        # Catch ultra-bright stars (e.g. Vega G=0.03, Sirius G=-1.46) that saturate out
        # of Gaia DR3 completely, confirmed via bright 2MASS J or AllWISE W1 counterparts.
        missing_gaia = ~avail
        ir_sat = np.zeros(n, dtype=bool)
        if "twomass" in enabled_surveys:
            j_mag = _num_col(df, "Jmag")
            ir_sat |= missing_gaia & np.isfinite(j_mag) & (j_mag < 6.0)
        if "allwise" in enabled_surveys:
            w1_mag = _num_col(df, "W1mag")
            ir_sat |= missing_gaia & np.isfinite(w1_mag) & (w1_mag < 6.0)
        if "ztf" in enabled_surveys:
            ztf_mag = _num_col(df, "ztf_medianmag")
            ir_sat |= missing_gaia & np.isfinite(ztf_mag) & (ztf_mag < 12.0)

        risk = np.where(ir_sat, 1.0, risk)
        avail = avail | ir_sat
        return np.clip(risk, 0.0, 1.0), avail

    if "ztf" in enabled_surveys:
        ztf_mag = _num_col(df, "ztf_medianmag")
        bright_ztf = np.where(np.isfinite(ztf_mag) & (ztf_mag < 13.5), np.clip((13.5 - ztf_mag) / 2.5, 0.25, 1.0), 0.0)
        faint_ztf = np.where(np.isfinite(ztf_mag) & (ztf_mag > 20.0), np.clip((ztf_mag - 20.0) / 1.5, 0.25, 1.0), 0.0)
        avail = np.isfinite(ztf_mag)
        return np.clip(np.maximum(bright_ztf, faint_ztf), 0.0, 1.0), avail

    return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)


def _riello_expected_excess_factor(bp_rp: np.ndarray) -> np.ndarray:
    """Riello et al. (2021) Eq. 6 nominal Gaia DR3 BP/RP excess factor locus."""
    c_exp = np.full_like(bp_rp, 1.18, dtype=float)
    m1 = np.isfinite(bp_rp) & (bp_rp < 0.5)
    m2 = np.isfinite(bp_rp) & (bp_rp >= 0.5) & (bp_rp < 4.0)
    m3 = np.isfinite(bp_rp) & (bp_rp >= 4.0)

    x1 = bp_rp[m1]
    c_exp[m1] = 1.154360 + 0.033772 * x1 + 0.032277 * (x1 ** 2)

    x2 = bp_rp[m2]
    c_exp[m2] = 1.162004 + 0.011464 * x2 + 0.049255 * (x2 ** 2) - 0.005879 * (x2 ** 3)

    x3 = bp_rp[m3]
    c_exp[m3] = 1.057572 + 0.140537 * x3
    return c_exp


def compute_bp_rp_ruwe_risk(
    df: pd.DataFrame,
    enabled_surveys: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Prism Excess & Astrometric RUWE Noise Risk (metric 4).

    Uses Riello et al. (2021) color-corrected ``phot_bp_rp_excess_factor``
    residual ``C*`` combined with Gaia DR3 ``ruwe > 1.4``.
    """
    n = len(df)
    if "gaia" not in enabled_surveys:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool), np.full(n, np.nan)

    bp = _num_col(df, "phot_bp_mean_mag")
    rp = _num_col(df, "phot_rp_mean_mag")
    excess = _num_col(df, "phot_bp_rp_excess_factor")
    ruwe = _num_col(df, "ruwe")

    bp_rp = bp - rp
    c_exp = _riello_expected_excess_factor(bp_rp)
    c_star = np.where(np.isfinite(excess) & np.isfinite(bp_rp), excess - c_exp, np.nan)

    # Excess factor residual risk (|C*| > 0.12 indicates BP/RP prism contamination)
    c_risk = np.where(
        np.isfinite(c_star),
        np.clip((np.abs(c_star) - 0.08) / 0.30, 0.0, 1.0),
        0.0,
    )

    # RUWE risk: nominal ~ 1.0; > 1.4 indicates perturbed astrometric PSF fit
    ruwe_risk = np.where(
        np.isfinite(ruwe),
        np.where(
            ruwe > 1.4,
            np.clip(0.45 + (ruwe - 1.4) / 1.8, 0.45, 1.0),
            np.clip((ruwe - 1.15) / 0.55, 0.0, 0.40),
        ),
        0.0,
    )

    # Combine via noisy-OR so either severe excess or severe RUWE flags the star
    combined = 1.0 - (1.0 - c_risk) * (1.0 - ruwe_risk)
    avail = np.isfinite(ruwe) | np.isfinite(c_star)
    return np.clip(combined, 0.0, 1.0), avail, c_star


def _parse_twomass_cflg_risk(cflg: Any, qflg: Any) -> float:
    """Score 2MASS Cflg contamination/confusion and Qflg quality flags."""
    risk = 0.0
    if isinstance(cflg, str):
        s = cflg.strip()
        if s and s.lower() not in {"nan", "none", "---"}:
            # '0' is uncontaminated; non-'0' characters ('p','d','s','b','c') indicate contamination
            flagged = sum(1 for ch in s[:3] if ch not in {"0", " ", "-"})
            if flagged > 0:
                risk = max(risk, min(1.0, 0.50 + 0.25 * (flagged - 1)))
    if isinstance(qflg, str):
        q = qflg.strip().upper()
        if q and q not in {"NAN", "NONE", "---"}:
            poor = sum(1 for ch in q[:3] if ch in {"D", "E", "F", "U", "X"})
            if poor == 3:
                risk = max(risk, 0.45)
            elif poor >= 2:
                risk = max(risk, 0.25)
    return float(np.clip(risk, 0.0, 1.0))


def _parse_allwise_ccf_risk(ccf: Any) -> float:
    """Score AllWISE ccf contamination/confusion flags (W1, W2, W3, W4).

    Distinguishes uppercase spurious-detection flags (D/P/H/O) from lowercase
    possible-contamination warnings (d/p/h/o).
    """
    if not isinstance(ccf, str):
        return 0.0
    s = ccf.strip()
    if not s or s.lower() in {"nan", "none", "---"}:
        return 0.0

    upper_flags = {"D", "P", "H", "O"}
    w12 = s[:2]
    w34 = s[2:4]

    w12_upper = sum(1 for ch in w12 if ch in upper_flags)
    w12_lower = sum(1 for ch in w12 if ch not in {"0", " ", "-"} and ch not in upper_flags)
    w34_any = sum(1 for ch in w34 if ch not in {"0", " ", "-"})

    if w12_upper >= 2:
        return 1.0
    if w12_upper == 1:
        return 0.80
    if w12_lower >= 2:
        return 0.50
    if w12_lower == 1:
        return 0.35
    if w34_any >= 2:
        return 0.25
    if w34_any == 1:
        return 0.15
    return 0.0


def compute_ir_confusion_risk(
    df: pd.DataFrame,
    enabled_surveys: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute IR/Catalog Confusion Flag Risk (metric 5).

    Parses 2MASS ``Cflg`` / ``Qflg`` and AllWISE ``ccf`` diffraction-spike,
    persistence, halo, and scattered-light flags.
    """
    n = len(df)
    sub_risks: list[np.ndarray] = []
    sub_avail: list[np.ndarray] = []

    if "twomass" in enabled_surveys:
        tm_matched = df.get("twomass_matched", pd.Series(False, index=df.index)).to_numpy(dtype=bool)
        cflg_col = df.get("Cflg", pd.Series("", index=df.index)).tolist()
        qflg_col = df.get("Qflg", pd.Series("", index=df.index)).tolist()
        tm_r = np.array([_parse_twomass_cflg_risk(c, q) for c, q in zip(cflg_col, qflg_col)], dtype=float)
        sub_risks.append(tm_r)
        sub_avail.append(tm_matched)

    if "allwise" in enabled_surveys:
        wise_matched = df.get("allwise_matched", pd.Series(False, index=df.index)).to_numpy(dtype=bool)
        ccf_col = df.get("ccf", pd.Series("", index=df.index)).tolist()
        wise_r = np.array([_parse_allwise_ccf_risk(c) for c in ccf_col], dtype=float)
        sub_risks.append(wise_r)
        sub_avail.append(wise_matched)

    if not sub_risks:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=bool)

    risk_mat = np.column_stack(sub_risks)
    avail_mat = np.column_stack(sub_avail)
    any_avail = np.any(avail_mat, axis=1)
    masked = np.where(avail_mat, risk_mat, 0.0)
    combined = np.where(any_avail, np.max(masked, axis=1), 0.0)
    return np.clip(combined, 0.0, 1.0), any_avail


def compute_all_metrics(
    merged_df: pd.DataFrame,
    gaia_ref: pd.DataFrame | None = None,
    ps1_catalog: pd.DataFrame | None = None,
    twomass_catalog: pd.DataFrame | None = None,
    enabled_surveys: set[str] | None = None,
) -> MetricsOutput:
    """Compute all 5 contamination risk metrics and availability masks."""
    surveys = set(enabled_surveys) if enabled_surveys is not None else {
        "gaia", "ps1", "ztf", "twomass", "allwise", "sdss_galex"
    }
    out = merged_df.copy()

    blending_risk, blending_avail, min_sep = compute_blending_risk(
        out, gaia_ref, ps1_catalog, twomass_catalog, surveys
    )
    morph_risk, morph_avail = compute_morphology_risk(out, surveys)
    dyn_risk, dyn_avail = compute_dynamic_range_risk(out, surveys)
    bp_ruwe_risk, bp_ruwe_avail, c_star = compute_bp_rp_ruwe_risk(out, surveys)
    ir_risk, ir_avail = compute_ir_confusion_risk(out, surveys)

    out["blending_risk"] = np.round(blending_risk, 4)
    out["morphology_risk"] = np.round(morph_risk, 4)
    out["dynamic_range_risk"] = np.round(dyn_risk, 4)
    out["bp_rp_ruwe_risk"] = np.round(bp_ruwe_risk, 4)
    out["ir_confusion_risk"] = np.round(ir_risk, 4)

    out["blending_avail"] = blending_avail
    out["morphology_avail"] = morph_avail
    out["dynamic_range_avail"] = dyn_avail
    out["bp_rp_ruwe_avail"] = bp_ruwe_avail
    out["ir_confusion_avail"] = ir_avail

    out["min_neighbor_sep_arcsec"] = np.round(min_sep, 3)
    out["bp_rp_excess_residual"] = np.round(c_star, 4)

    return MetricsOutput(table=out)

