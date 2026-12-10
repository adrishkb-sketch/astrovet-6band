"""Parallel 6-survey astronomical catalog fetchers with caching and fallbacks."""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable

import astropy.units as u
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astroquery.gaia import Gaia
from astroquery.ipac.irsa import Irsa
from astroquery.mast import Catalogs
from astroquery.vizier import Vizier
from sklearn.neighbors import BallTree

from .cache import CatalogCache
from .config import (
    ALL_SURVEYS,
    CROSSMATCH_RADIUS_ARCSEC,
    PS1_MIN_DEC_DEG,
    SDSS_MIN_DEC_DEG,
    ZTF_MIN_DEC_DEG,
    QueryConfig,
)

_ARCSEC_TO_RAD = np.pi / (180.0 * 3600.0)


@dataclass
class SurveyFetchResult:
    """Result returned by a single survey catalog fetcher."""

    survey: str
    table: pd.DataFrame
    in_footprint: bool
    source: str
    status: str = "ok"
    error: str | None = None
    elapsed_sec: float = 0.0
    cache_hit: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MultiSurveyData:
    """Bundle of all fetched catalog tables and per-survey status metadata."""

    gaia: SurveyFetchResult | None = None
    ps1: SurveyFetchResult | None = None
    ztf: SurveyFetchResult | None = None
    twomass: SurveyFetchResult | None = None
    allwise: SurveyFetchResult | None = None
    sdss: SurveyFetchResult | None = None
    galex: SurveyFetchResult | None = None

    def summary_dict(self) -> dict[str, dict[str, Any]]:
        """Return JSON-serializable status summary for each survey."""
        out: dict[str, dict[str, Any]] = {}
        mapping = {
            "gaia": self.gaia,
            "ps1": self.ps1,
            "ztf": self.ztf,
            "twomass": self.twomass,
            "allwise": self.allwise,
            "sdss": self.sdss,
            "galex": self.galex,
        }
        for name, res in mapping.items():
            if res is None:
                continue
            out[name] = {
                "status": res.status,
                "in_footprint": res.in_footprint,
                "row_count": int(len(res.table)),
                "source": res.source,
                "elapsed_sec": round(res.elapsed_sec, 3),
                "cache_hit": res.cache_hit,
                "error": res.error,
            }
        return out


def _decode_string_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Decode bytes/object string columns cleanly."""
    for col in cols:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda v: v.decode("utf-8", errors="ignore").strip()
                if isinstance(v, (bytes, bytearray))
                else ("" if pd.isna(v) else str(v).strip())
            )
    return df


def _with_retries(
    fn: Callable[[], pd.DataFrame],
    max_retries: int,
    backoff_sec: float,
) -> pd.DataFrame:
    """Execute a query callable with bounded retries and linear backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff_sec * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _cached_query(
    cache: CatalogCache | None,
    survey: str,
    params: dict[str, Any],
    use_cache: bool,
    fetcher: Callable[[], tuple[pd.DataFrame, bool, str]],
) -> SurveyFetchResult:
    """Look up cached survey table or execute ``fetcher`` with timing & error capture."""
    t0 = time.perf_counter()
    if use_cache and cache is not None:
        hit = cache.get(survey, params)
        if hit is not None:
            df, meta = hit
            return SurveyFetchResult(
                survey=survey,
                table=df,
                in_footprint=bool(meta.get("in_footprint", True)),
                source=str(meta.get("source", "cache")),
                status=str(meta.get("status", "ok")),
                error=meta.get("error"),
                elapsed_sec=time.perf_counter() - t0,
                cache_hit=True,
            )

    try:
        df, in_fp, src = fetcher()
        if use_cache and cache is not None:
            cache.put(
                survey,
                params,
                df,
                metadata={"in_footprint": in_fp, "source": src, "status": "ok"},
            )
        return SurveyFetchResult(
            survey=survey,
            table=df,
            in_footprint=in_fp,
            source=src,
            status="ok" if in_fp else "out_of_footprint",
            elapsed_sec=time.perf_counter() - t0,
            cache_hit=False,
        )
    except Exception as exc:
        return SurveyFetchResult(
            survey=survey,
            table=pd.DataFrame(),
            in_footprint=True,
            source="error",
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            elapsed_sec=time.perf_counter() - t0,
            cache_hit=False,
        )


# ---------------------------------------------------------------------------
# Individual Survey Cone Fetchers
# ---------------------------------------------------------------------------


def _query_gaia_vizier_fallback(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
) -> pd.DataFrame | None:
    """Fall back to VizieR Gaia DR3 (``I/355/gaiadr3``) and normalize schema."""
    viz_cols = [
        "Source", "RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Plx", "RUWE",
        "Gmag", "FG", "e_FG", "BPmag", "RPmag", "E(BP/RP)",
    ]
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    row_limit = max(500, min(int(config.max_gaia_rows), 5000))
    for server in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"):
        try:
            v = Vizier(columns=viz_cols, row_limit=row_limit)
            v.TIMEOUT = min(int(config.timeout_sec), 20)
            v.VIZIER_SERVER = server
            res = v.query_region(coord, radius=radius_deg * u.deg, catalog="I/355/gaiadr3")
            if res is None or len(res) == 0:
                return pd.DataFrame(
                    columns=[
                        "source_id", "ra", "dec", "pmra", "pmdec", "parallax", "ruwe",
                        "phot_g_mean_mag", "phot_g_mean_flux_over_error",
                        "phot_bp_mean_mag", "phot_rp_mean_mag", "phot_bp_rp_excess_factor",
                    ]
                )
            raw = res[0].to_pandas()
            fg = pd.to_numeric(raw.get("FG", np.nan), errors="coerce")
            e_fg = pd.to_numeric(raw.get("e_FG", np.nan), errors="coerce")
            flux_snr = np.where(np.isfinite(fg) & np.isfinite(e_fg) & (e_fg > 0), fg / e_fg, np.nan)

            excess_col = "E(BP/RP)" if "E(BP/RP)" in raw.columns else (
                "E_BP_RP_" if "E_BP_RP_" in raw.columns else None
            )
            excess_vals = (
                pd.to_numeric(raw[excess_col], errors="coerce")
                if excess_col is not None
                else np.nan
            )

            df = pd.DataFrame(
                {
                    "source_id": raw["Source"].astype(str) if "Source" in raw.columns else "",
                    "ra": pd.to_numeric(raw.get("RA_ICRS", np.nan), errors="coerce"),
                    "dec": pd.to_numeric(raw.get("DE_ICRS", np.nan), errors="coerce"),
                    "pmra": pd.to_numeric(raw.get("pmRA", np.nan), errors="coerce"),
                    "pmdec": pd.to_numeric(raw.get("pmDE", np.nan), errors="coerce"),
                    "parallax": pd.to_numeric(raw.get("Plx", np.nan), errors="coerce"),
                    "ruwe": pd.to_numeric(raw.get("RUWE", np.nan), errors="coerce"),
                    "phot_g_mean_mag": pd.to_numeric(raw.get("Gmag", np.nan), errors="coerce"),
                    "phot_g_mean_flux_over_error": flux_snr,
                    "phot_bp_mean_mag": pd.to_numeric(raw.get("BPmag", np.nan), errors="coerce"),
                    "phot_rp_mean_mag": pd.to_numeric(raw.get("RPmag", np.nan), errors="coerce"),
                    "phot_bp_rp_excess_factor": excess_vals,
                }
            )
            return df
        except Exception:
            continue
    return None


def fetch_gaia_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch Gaia DR3 astrometry and photometry with VizieR ``I/355/gaiadr3`` fallback."""
    params = {
        "ra": round(ra, 6),
        "dec": round(dec, 6),
        "radius_deg": round(radius_deg, 6),
        "max_rows": config.max_gaia_rows,
    }

    def _run() -> tuple[pd.DataFrame, bool, str]:
        adql = f"""
        SELECT TOP {int(config.max_gaia_rows)}
            source_id, ra, dec, pmra, pmdec, parallax, ruwe,
            phot_g_mean_mag, phot_g_mean_flux_over_error,
            phot_bp_mean_mag, phot_rp_mean_mag, phot_bp_rp_excess_factor,
            DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.7f}, {dec:.7f})) AS _dist_deg
        FROM gaiadr3.gaia_source
        WHERE 1 = CONTAINS(
            POINT('ICRS', ra, dec),
            CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_deg:.7f})
        )
        ORDER BY _dist_deg ASC
        """

        def _call_esa() -> pd.DataFrame:
            job = Gaia.launch_job(adql)
            tbl = job.get_results()
            df = tbl.to_pandas()
            if "_dist_deg" in df.columns:
                df = df.drop(columns=["_dist_deg"])
            if "source_id" in df.columns:
                df["source_id"] = df["source_id"].astype(str)
            return df

        esa_exc: Exception | None = None
        try:
            df_esa = _with_retries(_call_esa, config.max_retries, config.retry_backoff_sec)
            if len(df_esa) > 0:
                return df_esa, True, "gaiadr3.gaia_source"
        except Exception as exc:
            esa_exc = exc

        # Automatic fallback to VizieR I/355/gaiadr3 when ESA Gaia fails or returns 0 rows
        df_viz = _query_gaia_vizier_fallback(ra, dec, radius_deg, config)
        if df_viz is not None:
            return df_viz, True, "vizier.I/355/gaiadr3"

        if esa_exc is not None:
            raise esa_exc
        return pd.DataFrame(
            columns=[
                "source_id", "ra", "dec", "pmra", "pmdec", "parallax", "ruwe",
                "phot_g_mean_mag", "phot_g_mean_flux_over_error",
                "phot_bp_mean_mag", "phot_rp_mean_mag", "phot_bp_rp_excess_factor",
            ]
        ), True, "gaiadr3.gaia_source"

    return _cached_query(cache, "gaia", params, config.use_cache, _run)


def fetch_ps1_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch Pan-STARRS1 DR2 mean photometry via MAST."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        if dec + radius_deg < PS1_MIN_DEC_DEG:
            cols = [
                "raMean", "decMean", "nDetections",
                "gMeanPSFMag", "gMeanKronMag", "rMeanPSFMag", "rMeanKronMag",
            ]
            return pd.DataFrame(columns=cols), False, "out_of_footprint"

        cols = [
            "raMean", "decMean", "nDetections",
            "gMeanPSFMag", "gMeanKronMag", "rMeanPSFMag", "rMeanKronMag",
        ]

        def _call() -> pd.DataFrame:
            # Fast MAST Pan-STARRS DR2 CSV endpoint (mirrors Catalogs.query_region)
            url = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/mean.csv"
            try:
                resp = requests.get(
                    url,
                    params={
                        "ra": f"{ra:.7f}",
                        "dec": f"{dec:.7f}",
                        "radius": f"{radius_deg:.7f}",
                        "columns": f"[{','.join(cols)}]",
                        "pagesize": 10000,
                    },
                    timeout=config.timeout_sec,
                )
                resp.raise_for_status()
                text = resp.text.strip()
                if not text:
                    return pd.DataFrame(columns=cols)
                df = pd.read_csv(io.StringIO(text))
            except Exception:
                coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
                Catalogs.TIMEOUT = int(config.timeout_sec)
                tbl = Catalogs.query_region(
                    coord,
                    radius=radius_deg * u.deg,
                    catalog="Panstarrs",
                    data_release="dr2",
                    table="mean",
                )
                df = tbl.to_pandas() if tbl is not None else pd.DataFrame(columns=cols)

            for c in cols:
                if c not in df.columns:
                    df[c] = np.nan
            df = df[cols].copy()
            for mag_col in ("gMeanPSFMag", "gMeanKronMag", "rMeanPSFMag", "rMeanKronMag"):
                vals = pd.to_numeric(df[mag_col], errors="coerce")
                df[mag_col] = vals.where(vals > -900.0, np.nan)
            return df

        df = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        in_fp = bool(dec >= PS1_MIN_DEC_DEG or len(df) > 0)
        return df, in_fp, "mast.panstarrs.dr2.mean"

    return _cached_query(cache, "ps1", params, config.use_cache, _run)


def fetch_ztf_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch ZTF DR24 via IRSA TAP with automatic fallback to ZTF DR22."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        cols = ["oid", "ra", "dec", "nobs", "ngoodobs", "medianmag", "magrms"]
        if dec + radius_deg < ZTF_MIN_DEC_DEG:
            return pd.DataFrame(columns=cols), False, "out_of_footprint"

        def _query_table(table_name: str) -> pd.DataFrame:
            adql = f"""
            SELECT TOP 10000 oid, ra, dec, nobs, ngoodobs, medianmag, magrms
            FROM {table_name}
            WHERE CONTAINS(
                POINT('ICRS', ra, dec),
                CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_deg:.7f})
            ) = 1
            """
            res = Irsa.query_tap(adql)
            tbl = res.to_table()
            df = tbl.to_pandas()
            if "oid" in df.columns:
                df["oid"] = df["oid"].astype(str)
            return df

        def _call() -> tuple[pd.DataFrame, str]:
            try:
                return _query_table("ztf_objects_dr24"), "irsa.ztf_objects_dr24"
            except Exception:
                return _query_table("ztf_objects_dr22"), "irsa.ztf_objects_dr22"

        df, src = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        in_fp = bool(dec >= ZTF_MIN_DEC_DEG or len(df) > 0)
        return df, in_fp, src

    return _cached_query(cache, "ztf", params, config.use_cache, _run)


def _query_vizier_mirrors(
    coord: SkyCoord,
    radius_deg: float,
    catalog: str,
    columns: list[str],
    timeout_sec: float,
) -> pd.DataFrame | None:
    """Try VizieR mirrors with bounded timeout; return None if unreachable."""
    for server in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"):
        try:
            v = Vizier(columns=columns, row_limit=10000)
            v.TIMEOUT = min(int(timeout_sec), 15)
            v.VIZIER_SERVER = server
            res = v.query_region(coord, radius=radius_deg * u.deg, catalog=catalog)
            if res is None or len(res) == 0:
                return pd.DataFrame(columns=columns)
            return res[0].to_pandas()
        except Exception:
            continue
    return None


def fetch_twomass_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch 2MASS PSC via VizieR ``II/246`` with IRSA TAP ``fp_psc`` fallback."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        cols = ["RAJ2000", "DEJ2000", "Jmag", "Hmag", "Kmag", "Qflg", "Cflg"]
        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

        def _call() -> tuple[pd.DataFrame, str]:
            df = _query_vizier_mirrors(coord, radius_deg, "II/246/out", cols, config.timeout_sec)
            if df is not None:
                return _decode_string_cols(df, ["Qflg", "Cflg"]), "vizier.II/246/out"

            adql = f"""
            SELECT TOP 10000
                ra AS RAJ2000, dec AS DEJ2000,
                j_m AS Jmag, h_m AS Hmag, k_m AS Kmag,
                ph_qual AS Qflg, cc_flg AS Cflg
            FROM fp_psc
            WHERE CONTAINS(
                POINT('ICRS', ra, dec),
                CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_deg:.7f})
            ) = 1
            """
            tbl = Irsa.query_tap(adql).to_table()
            df_irsa = tbl.to_pandas()
            # Normalize lowercase IRSA column aliases
            rename_map = {
                "raj2000": "RAJ2000",
                "dej2000": "DEJ2000",
                "jmag": "Jmag",
                "hmag": "Hmag",
                "kmag": "Kmag",
                "qflg": "Qflg",
                "cflg": "Cflg",
            }
            df_irsa = df_irsa.rename(columns=rename_map)
            return _decode_string_cols(df_irsa, ["Qflg", "Cflg"]), "irsa.fp_psc"

        df, src = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        for c in cols:
            if c not in df.columns:
                df[c] = "" if c in {"Qflg", "Cflg"} else np.nan
        return df[cols], True, src

    return _cached_query(cache, "twomass", params, config.use_cache, _run)


def fetch_allwise_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch AllWISE via VizieR ``II/328/allwise`` with IRSA TAP fallback."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        cols = ["RAJ2000", "DEJ2000", "W1mag", "W2mag", "ccf", "ext_flg"]
        viz_cols = ["RAJ2000", "DEJ2000", "W1mag", "W2mag", "ccf", "ex"]
        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

        def _call() -> tuple[pd.DataFrame, str]:
            df = _query_vizier_mirrors(coord, radius_deg, "II/328/allwise", viz_cols, config.timeout_sec)
            if df is not None and len(df) > 0:
                if "ex" in df.columns and "ext_flg" not in df.columns:
                    df = df.rename(columns={"ex": "ext_flg"})
                return _decode_string_cols(df, ["ccf"]), "vizier.II/328/allwise"

            adql = f"""
            SELECT TOP 10000
                ra AS RAJ2000, dec AS DEJ2000,
                w1mpro AS W1mag, w2mpro AS W2mag,
                cc_flags AS ccf, ext_flg
            FROM allwise_p3as_psd
            WHERE CONTAINS(
                POINT('ICRS', ra, dec),
                CIRCLE('ICRS', {ra:.7f}, {dec:.7f}, {radius_deg:.7f})
            ) = 1
            """
            tbl = Irsa.query_tap(adql).to_table()
            df_irsa = tbl.to_pandas()
            rename_map = {
                "raj2000": "RAJ2000",
                "dej2000": "DEJ2000",
                "w1mag": "W1mag",
                "w2mag": "W2mag",
            }
            df_irsa = df_irsa.rename(columns=rename_map)
            return _decode_string_cols(df_irsa, ["ccf"]), "irsa.allwise_p3as_psd"

        df, src = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        for c in cols:
            if c not in df.columns:
                df[c] = "" if c == "ccf" else np.nan
        return df[cols], True, src

    return _cached_query(cache, "allwise", params, config.use_cache, _run)


def fetch_sdss_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch SDSS DR16/DR17 morphology & photometry via VizieR or SkyServer."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        cols = ["RA_ICRS", "DE_ICRS", "cl", "gmag", "rmag", "imag"]
        if dec + radius_deg < SDSS_MIN_DEC_DEG:
            return pd.DataFrame(columns=cols), False, "out_of_footprint"

        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

        def _call() -> tuple[pd.DataFrame, str]:
            df = _query_vizier_mirrors(coord, radius_deg, "V/154/sdss16", cols, config.timeout_sec)
            if df is not None:
                return df, "vizier.V/154/sdss16"

            radius_arcmin = min(radius_deg * 60.0, 60.0)
            sql = (
                "SELECT TOP 10000 "
                "p.ra AS RA_ICRS, p.dec AS DE_ICRS, p.type AS cl, "
                "p.g AS gmag, p.r AS rmag, p.i AS imag "
                f"FROM PhotoObjAll p JOIN dbo.fGetNearbyObjEq({ra:.7f}, {dec:.7f}, {radius_arcmin:.4f}) n "
                "ON p.objID = n.objID "
                "WHERE p.clean = 1 OR p.type IN (3, 6)"
            )
            resp = requests.get(
                "https://skyserver.sdss.org/dr17/SkyServerWS/SearchTools/SqlSearch",
                params={"cmd": sql, "format": "csv"},
                timeout=config.timeout_sec,
            )
            resp.raise_for_status()
            lines = [ln for ln in resp.text.splitlines() if ln and not ln.startswith("#")]
            if len(lines) <= 1:
                return pd.DataFrame(columns=cols), "sdss.dr17.skyserver"
            df_sky = pd.read_csv(io.StringIO("\n".join(lines)))
            return df_sky, "sdss.dr17.skyserver"

        df, src = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        in_fp = bool(len(df) > 0)
        return df[cols], in_fp, src

    return _cached_query(cache, "sdss", params, config.use_cache, _run)


def fetch_galex_cone(
    ra: float,
    dec: float,
    radius_deg: float,
    config: QueryConfig,
    cache: CatalogCache | None = None,
) -> SurveyFetchResult:
    """Fetch GALEX AIS UV counterparts via VizieR ``II/335/galex_ais`` or MAST."""
    params = {"ra": round(ra, 6), "dec": round(dec, 6), "radius_deg": round(radius_deg, 6)}

    def _run() -> tuple[pd.DataFrame, bool, str]:
        cols = ["RAJ2000", "DEJ2000", "FUVmag", "NUVmag"]
        coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")

        def _call() -> tuple[pd.DataFrame, str]:
            df = _query_vizier_mirrors(coord, radius_deg, "II/335/galex_ais", cols, config.timeout_sec)
            if df is not None:
                return df, "vizier.II/335/galex_ais"

            Catalogs.TIMEOUT = int(config.timeout_sec)
            tbl = Catalogs.query_region(coord, radius=radius_deg * u.deg, catalog="Galex")
            if tbl is None or len(tbl) == 0:
                return pd.DataFrame(columns=cols), "mast.galex"
            df_mast = tbl.to_pandas().rename(
                columns={"ra": "RAJ2000", "dec": "DEJ2000", "fuv_mag": "FUVmag", "nuv_mag": "NUVmag"}
            )
            return df_mast, "mast.galex"

        df, src = _with_retries(_call, config.max_retries, config.retry_backoff_sec)
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        in_fp = bool(len(df) > 0)
        return df[cols], in_fp, src

    return _cached_query(cache, "galex", params, config.use_cache, _run)


# ---------------------------------------------------------------------------
# Parallel Multi-Survey Fetchers (Field Mode & CSV Mode)
# ---------------------------------------------------------------------------


def fetch_field_catalogs(
    ra: float,
    dec: float,
    radius_deg: float,
    enabled_surveys: set[str] | None = None,
    config: QueryConfig | None = None,
    cache: CatalogCache | None = None,
) -> MultiSurveyData:
    """Fetch all enabled surveys in parallel for a sky cone."""
    cfg = config or QueryConfig()
    c = cache if cache is not None else (CatalogCache(cfg.cache_dir) if cfg.use_cache else None)
    surveys = set(enabled_surveys) if enabled_surveys is not None else set(ALL_SURVEYS)

    tasks: dict[str, Callable[[], SurveyFetchResult]] = {}
    if "gaia" in surveys:
        tasks["gaia"] = lambda: fetch_gaia_cone(ra, dec, radius_deg, cfg, c)
    if "ps1" in surveys:
        tasks["ps1"] = lambda: fetch_ps1_cone(ra, dec, radius_deg, cfg, c)
    if "ztf" in surveys:
        tasks["ztf"] = lambda: fetch_ztf_cone(ra, dec, radius_deg, cfg, c)
    if "twomass" in surveys:
        tasks["twomass"] = lambda: fetch_twomass_cone(ra, dec, radius_deg, cfg, c)
    if "allwise" in surveys:
        tasks["allwise"] = lambda: fetch_allwise_cone(ra, dec, radius_deg, cfg, c)
    if "sdss_galex" in surveys:
        tasks["sdss"] = lambda: fetch_sdss_cone(ra, dec, radius_deg, cfg, c)
        tasks["galex"] = lambda: fetch_galex_cone(ra, dec, radius_deg, cfg, c)

    bundle = MultiSurveyData()
    with ThreadPoolExecutor(max_workers=min(cfg.max_workers, max(len(tasks), 1))) as pool:
        future_map = {pool.submit(fn): key for key, fn in tasks.items()}
        for fut in as_completed(future_map):
            key = future_map[fut]
            setattr(bundle, key, fut.result())

    return bundle


def _cluster_sky_points(
    ra: np.ndarray,
    dec: np.ndarray,
    max_cluster_radius_deg: float = 0.25,
    pad_deg: float = 0.01,
) -> list[tuple[float, float, float]]:
    """Group arbitrary sky coordinates into compact covering cones."""
    coords = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
    unassigned = np.ones(len(ra), dtype=bool)
    cones: list[tuple[float, float, float]] = []

    while np.any(unassigned):
        idx0 = int(np.argmax(unassigned))
        seed = coords[idx0]
        seps = seed.separation(coords).deg
        members = unassigned & (seps <= max_cluster_radius_deg)
        member_coords = coords[members]
        # Compute centroid in Cartesian unit vector space
        xyz = member_coords.cartesian.xyz.value
        mean_xyz = np.mean(xyz, axis=1)
        norm = np.linalg.norm(mean_xyz)
        if norm > 0:
            mean_xyz /= norm
        c_ra = float(np.rad2deg(np.arctan2(mean_xyz[1], mean_xyz[0])) % 360.0)
        c_dec = float(np.rad2deg(np.arcsin(np.clip(mean_xyz[2], -1.0, 1.0))))
        center = SkyCoord(ra=c_ra * u.deg, dec=c_dec * u.deg, frame="icrs")
        r_deg = float(np.max(center.separation(member_coords).deg)) + pad_deg
        cones.append((c_ra, c_dec, min(max(r_deg, 0.01), 0.6)))
        unassigned[members] = False

    return cones


def _merge_cluster_results(results: list[SurveyFetchResult], survey: str) -> SurveyFetchResult:
    """Concatenate and deduplicate SurveyFetchResult tables across spatial clusters."""
    if not results:
        return SurveyFetchResult(survey=survey, table=pd.DataFrame(), in_footprint=False, source="none")

    dfs = [r.table for r in results if len(r.table) > 0]
    merged = pd.concat(dfs, ignore_index=True).drop_duplicates() if dfs else pd.DataFrame()
    in_fp = any(r.in_footprint for r in results)
    errors = [r.error for r in results if r.error]
    status = "error" if (errors and len(merged) == 0) else ("ok" if in_fp else "out_of_footprint")
    return SurveyFetchResult(
        survey=survey,
        table=merged,
        in_footprint=in_fp,
        source=results[0].source,
        status=status,
        error="; ".join(errors) if errors else None,
        elapsed_sec=sum(r.elapsed_sec for r in results),
        cache_hit=all(r.cache_hit for r in results),
    )


def fetch_csv_catalogs(
    candidates_df: pd.DataFrame,
    enabled_surveys: set[str] | None = None,
    config: QueryConfig | None = None,
    cache: CatalogCache | None = None,
) -> MultiSurveyData:
    """Fetch catalogs covering an uploaded table of candidate ``(ra, dec)`` coordinates."""
    cfg = config or QueryConfig()
    c = cache if cache is not None else (CatalogCache(cfg.cache_dir) if cfg.use_cache else None)
    ra = pd.to_numeric(candidates_df["ra"], errors="coerce").to_numpy(dtype=float)
    dec = pd.to_numeric(candidates_df["dec"], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(ra) & np.isfinite(dec)
    ra, dec = ra[valid], dec[valid]

    if len(ra) == 0:
        return MultiSurveyData()

    cones = _cluster_sky_points(ra, dec, max_cluster_radius_deg=0.25, pad_deg=0.015)
    if len(cones) == 1:
        c_ra, c_dec, c_rad = cones[0]
        return fetch_field_catalogs(c_ra, c_dec, c_rad, enabled_surveys, cfg, c)

    # Multi-cone parallel fetch for sparse all-sky CSV lists
    per_cone: list[MultiSurveyData] = []
    with ThreadPoolExecutor(max_workers=min(4, len(cones))) as pool:
        futs = [
            pool.submit(fetch_field_catalogs, c_ra, c_dec, c_rad, enabled_surveys, cfg, c)
            for c_ra, c_dec, c_rad in cones
        ]
        for fut in as_completed(futs):
            per_cone.append(fut.result())
    bundle = MultiSurveyData()
    for attr in ("gaia", "ps1", "ztf", "twomass", "allwise", "sdss", "galex"):
        res_list = [getattr(b, attr) for b in per_cone if getattr(b, attr) is not None]
        if res_list:
            setattr(bundle, attr, _merge_cluster_results(res_list, attr))
    return bundle


# ---------------------------------------------------------------------------
# Cross-Matching Helper
# ---------------------------------------------------------------------------


def crossmatch_catalog(
    base_df: pd.DataFrame,
    cat_df: pd.DataFrame | None,
    cat_ra_col: str,
    cat_dec_col: str,
    max_sep_arcsec: float,
    prefix: str,
    keep_cols: list[str],
    rename_map: dict[str, str] | None = None,
    bright_col: str | None = None,
    strict_nearest_arcsec: float = 1.5,
) -> pd.DataFrame:
    """Attach nearest (or brightest within ``max_sep_arcsec``) counterpart columns."""
    out = base_df.copy()
    matched_col = f"{prefix}_matched"
    sep_col = f"{prefix}_sep_arcsec"
    out[matched_col] = False
    out[sep_col] = np.nan

    rename_map = rename_map or {}
    if cat_df is None or len(cat_df) == 0 or len(out) == 0:
        for col in keep_cols:
            target_col = rename_map.get(col, col)
            if target_col not in out.columns:
                out[target_col] = np.nan
        return out

    cat_ra = pd.to_numeric(cat_df[cat_ra_col], errors="coerce").to_numpy(dtype=float)
    cat_dec = pd.to_numeric(cat_df[cat_dec_col], errors="coerce").to_numpy(dtype=float)
    valid_cat = np.isfinite(cat_ra) & np.isfinite(cat_dec)
    if not np.any(valid_cat):
        for col in keep_cols:
            target_col = rename_map.get(col, col)
            if target_col not in out.columns:
                out[target_col] = np.nan
        return out

    cat_sub = cat_df.loc[valid_cat].reset_index(drop=True)
    tree = BallTree(
        np.deg2rad(np.column_stack([cat_dec[valid_cat], cat_ra[valid_cat]])),
        metric="haversine",
    )

    base_ra = pd.to_numeric(out["ra"], errors="coerce").to_numpy(dtype=float)
    base_dec = pd.to_numeric(out["dec"], errors="coerce").to_numpy(dtype=float)
    valid_base = np.isfinite(base_ra) & np.isfinite(base_dec)
    if not np.any(valid_base):
        for col in keep_cols:
            target_col = rename_map.get(col, col)
            if target_col not in out.columns:
                out[target_col] = np.nan
        return out

    q_rad = np.deg2rad(np.column_stack([base_dec[valid_base], base_ra[valid_base]]))
    matched_positions = np.where(valid_base)[0]

    matched_flag = np.zeros(len(out), dtype=bool)
    sep_arr = np.full(len(out), np.nan, dtype=float)
    row_match_idx = np.full(len(out), -1, dtype=int)

    if bright_col is not None and bright_col in cat_sub.columns:
        cat_mag = pd.to_numeric(cat_sub[bright_col], errors="coerce").to_numpy(dtype=float)
        ind_arr, dist_arr = tree.query_radius(
            q_rad, r=max_sep_arcsec * _ARCSEC_TO_RAD, return_distance=True, sort_results=True
        )
        for pos, cand_idxs, cand_dists in zip(matched_positions, ind_arr, dist_arr):
            if len(cand_idxs) == 0:
                continue
            cand_seps = cand_dists / _ARCSEC_TO_RAD
            # Prefer exact positional match within strict_nearest_arcsec; otherwise brightest in 5"
            tight = np.where(cand_seps <= strict_nearest_arcsec)[0]
            if len(tight) > 0:
                pick = int(tight[0])
            else:
                mags = cat_mag[cand_idxs]
                finite_mags = np.where(np.isfinite(mags), mags, 99.0)
                pick = int(np.argmin(finite_mags))
            matched_flag[pos] = True
            sep_arr[pos] = round(float(cand_seps[pick]), 3)
            row_match_idx[pos] = int(cand_idxs[pick])
    else:
        dists, idxs = tree.query(q_rad, k=1)
        seps_arcsec = dists[:, 0] / _ARCSEC_TO_RAD
        within = seps_arcsec <= max_sep_arcsec
        matched_flag[matched_positions[within]] = True
        sep_arr[matched_positions[within]] = np.round(seps_arcsec[within], 3)
        row_match_idx[matched_positions[within]] = idxs[within, 0]

    out[matched_col] = matched_flag
    out[sep_col] = sep_arr

    for col in keep_cols:
        target_col = rename_map.get(col, col)
        if col not in cat_sub.columns:
            if target_col not in out.columns:
                out[target_col] = np.nan
            continue
        src_vals = cat_sub[col].to_numpy()
        is_str = pd.api.types.is_string_dtype(cat_sub[col].dtype) or cat_sub[col].dtype == object
        if is_str:
            arr = np.full(len(out), "", dtype=object)
            mask = row_match_idx >= 0
            arr[mask] = src_vals[row_match_idx[mask]]
            out[target_col] = pd.Series(arr, index=out.index, dtype=object)
        else:
            arr_num = np.full(len(out), np.nan, dtype=float)
            mask = row_match_idx >= 0
            arr_num[mask] = pd.to_numeric(src_vals[row_match_idx[mask]], errors="coerce")
            out[target_col] = arr_num

    return out


def build_crossmatched_table(
    base_df: pd.DataFrame,
    bundle: MultiSurveyData,
    is_gaia_base: bool,
) -> pd.DataFrame:
    """Merge all fetched survey counterparts onto ``base_df``."""
    df = base_df.copy()

    if not is_gaia_base and bundle.gaia is not None:
        gaia_cols = [
            "source_id", "pmra", "pmdec", "parallax", "ruwe",
            "phot_g_mean_mag", "phot_g_mean_flux_over_error",
            "phot_bp_mean_mag", "phot_rp_mean_mag", "phot_bp_rp_excess_factor",
        ]
        # Preserve uploaded source_id if already present and non-empty
        has_user_id = "source_id" in df.columns and df["source_id"].astype(str).str.strip().ne("").all()
        rename = {"source_id": "gaia_source_id"} if has_user_id else {}
        df = crossmatch_catalog(
            df,
            bundle.gaia.table,
            "ra",
            "dec",
            CROSSMATCH_RADIUS_ARCSEC["gaia_csv"],
            "gaia",
            gaia_cols,
            rename_map=rename,
            bright_col="phot_g_mean_mag",
            strict_nearest_arcsec=1.5,
        )
    elif is_gaia_base:
        df["gaia_matched"] = True
        df["gaia_sep_arcsec"] = 0.0

    if bundle.ps1 is not None:
        df = crossmatch_catalog(
            df,
            bundle.ps1.table,
            "raMean",
            "decMean",
            CROSSMATCH_RADIUS_ARCSEC["ps1"],
            "ps1",
            ["nDetections", "gMeanPSFMag", "gMeanKronMag", "rMeanPSFMag", "rMeanKronMag"],
        )

    if bundle.ztf is not None:
        df = crossmatch_catalog(
            df,
            bundle.ztf.table,
            "ra",
            "dec",
            CROSSMATCH_RADIUS_ARCSEC["ztf"],
            "ztf",
            ["oid", "nobs", "ngoodobs", "medianmag", "magrms"],
            rename_map={
                "oid": "ztf_oid",
                "nobs": "ztf_nobs",
                "ngoodobs": "ztf_ngoodobs",
                "medianmag": "ztf_medianmag",
                "magrms": "ztf_magrms",
            },
        )

    if bundle.twomass is not None:
        df = crossmatch_catalog(
            df,
            bundle.twomass.table,
            "RAJ2000",
            "DEJ2000",
            CROSSMATCH_RADIUS_ARCSEC["twomass"],
            "twomass",
            ["Jmag", "Hmag", "Kmag", "Qflg", "Cflg"],
        )

    if bundle.allwise is not None:
        wise_radius = (
            CROSSMATCH_RADIUS_ARCSEC["allwise"]
            if is_gaia_base
            else CROSSMATCH_RADIUS_ARCSEC["allwise_csv"]
        )
        df = crossmatch_catalog(
            df,
            bundle.allwise.table,
            "RAJ2000",
            "DEJ2000",
            wise_radius,
            "allwise",
            ["W1mag", "W2mag", "ccf", "ext_flg"],
        )

    if bundle.sdss is not None:
        df = crossmatch_catalog(
            df,
            bundle.sdss.table,
            "RA_ICRS",
            "DE_ICRS",
            CROSSMATCH_RADIUS_ARCSEC["sdss"],
            "sdss",
            ["cl", "gmag", "rmag", "imag"],
            rename_map={
                "cl": "sdss_cl",
                "gmag": "sdss_gmag",
                "rmag": "sdss_rmag",
                "imag": "sdss_imag",
            },
        )

    if bundle.galex is not None:
        df = crossmatch_catalog(
            df,
            bundle.galex.table,
            "RAJ2000",
            "DEJ2000",
            CROSSMATCH_RADIUS_ARCSEC["galex"],
            "galex",
            ["FUVmag", "NUVmag"],
            rename_map={"FUVmag": "galex_FUVmag", "NUVmag": "galex_NUVmag"},
        )

    return df
