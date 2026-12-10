"""Unit tests for caching, pipeline orchestration, CLI, and FastAPI endpoints."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from astropy.table import Table

from astrovet_6band.app import app
from astrovet_6band.cache import CatalogCache
from astrovet_6band.cli import main as cli_main
from astrovet_6band.config import QueryConfig
from astrovet_6band.pipeline import prepare_candidates_dataframe, run_csv_vetting, run_field_vetting
from astrovet_6band.queries import MultiSurveyData, SurveyFetchResult, fetch_gaia_cone


def _mock_bundle() -> MultiSurveyData:
    gaia_df = pd.DataFrame(
        {
            "source_id": ["10001", "10002", "10003"],
            "ra": [29.4200, 29.4250, 29.4300],
            "dec": [37.7800, 37.7850, 37.7900],
            "pmra": [1.5, -0.4, 0.2],
            "pmdec": [-1.2, 0.3, -0.1],
            "parallax": [2.2, 0.5, 0.1],
            "ruwe": [1.02, 1.04, 1.05],
            "phot_g_mean_mag": [15.5, 16.8, 17.4],
            "phot_g_mean_flux_over_error": [450.0, 280.0, 210.0],
            "phot_bp_mean_mag": [15.9, 17.3, 17.9],
            "phot_rp_mean_mag": [15.1, 16.3, 16.9],
            "phot_bp_rp_excess_factor": [1.19, 1.20, 1.20],
        }
    )
    ps1_df = pd.DataFrame(
        {
            "raMean": [29.4200, 29.4250, 29.4300],
            "decMean": [37.7800, 37.7850, 37.7900],
            "nDetections": [12, 14, 10],
            "gMeanPSFMag": [15.8, 17.1, 18.2],
            "gMeanKronMag": [15.82, 17.11, 17.4],
            "rMeanPSFMag": [15.3, 16.6, 17.7],
            "rMeanKronMag": [15.31, 16.62, 17.0],
        }
    )
    ztf_df = pd.DataFrame(
        {
            "oid": ["901", "902", "903"],
            "ra": [29.4200, 29.4250, 29.4300],
            "dec": [37.7800, 37.7850, 37.7900],
            "nobs": [120, 95, 80],
            "ngoodobs": [118, 92, 78],
            "medianmag": [15.5, 16.8, 17.5],
            "magrms": [0.02, 0.03, 0.04],
        }
    )
    twomass_df = pd.DataFrame(
        {
            "RAJ2000": [29.4200, 29.4250, 29.4300],
            "DEJ2000": [37.7800, 37.7850, 37.7900],
            "Jmag": [14.5, 15.6, 16.1],
            "Hmag": [14.1, 15.2, 15.7],
            "Kmag": [14.0, 15.1, 15.6],
            "Qflg": ["AAA", "AAA", "DDE"],
            "Cflg": ["000", "d00", "p0c"],
        }
    )
    allwise_df = pd.DataFrame(
        {
            "RAJ2000": [29.4200, 29.4250, 29.4300],
            "DEJ2000": [37.7800, 37.7850, 37.7900],
            "W1mag": [13.9, 14.9, 15.2],
            "W2mag": [13.9, 14.8, 15.0],
            "ccf": ["0000", "D000", "P000"],
            "ext_flg": [0, 0, 2],
        }
    )
    sdss_df = pd.DataFrame(
        {
            "RA_ICRS": [29.4200, 29.4250, 29.4300],
            "DE_ICRS": [37.7800, 37.7850, 37.7900],
            "cl": [6, 6, 3],
            "gmag": [15.8, 17.1, 18.2],
            "rmag": [15.3, 16.6, 17.7],
            "imag": [15.1, 16.4, 17.4],
        }
    )
    galex_df = pd.DataFrame(columns=["RAJ2000", "DEJ2000", "FUVmag", "NUVmag"])
    return MultiSurveyData(
        gaia=SurveyFetchResult("gaia", gaia_df, True, "mock"),
        ps1=SurveyFetchResult("ps1", ps1_df, True, "mock"),
        ztf=SurveyFetchResult("ztf", ztf_df, True, "mock"),
        twomass=SurveyFetchResult("twomass", twomass_df, True, "mock"),
        allwise=SurveyFetchResult("allwise", allwise_df, True, "mock"),
        sdss=SurveyFetchResult("sdss", sdss_df, True, "mock"),
        galex=SurveyFetchResult("galex", galex_df, False, "mock"),
    )


def test_catalog_cache_roundtrip(tmp_path: Path) -> None:
    cache = CatalogCache(tmp_path / "cache")
    df = pd.DataFrame({"ra": [29.42], "dec": [37.78], "Cflg": ["000"]})
    params = {"ra": 29.42, "dec": 37.78, "radius_deg": 0.1}
    cache.put("twomass", params, df, metadata={"in_footprint": True, "source": "mock"})

    hit = cache.get("twomass", params)
    assert hit is not None
    loaded_df, meta = hit
    assert len(loaded_df) == 1
    assert meta["cache_hit"] is True
    assert cache.clear() == 1
    assert cache.get("twomass", params) is None


def test_prepare_candidates_dataframe_aliases() -> None:
    raw = pd.DataFrame({"ID": ["a", "b"], "RA_deg": [29.4, 30.0], "DEC_deg": [37.7, 38.0]})
    prep = prepare_candidates_dataframe(raw)
    assert list(prep.columns) == ["source_id", "ra", "dec"]
    assert prep["source_id"].tolist() == ["a", "b"]


def test_6band_catches_ir_and_morphology_missed_by_3band() -> None:
    bundle = _mock_bundle()
    res6 = run_field_vetting(29.42, 37.78, 0.1, enabled_surveys=None, bundle=bundle)
    res3 = run_field_vetting(29.42, 37.78, 0.1, enabled_surveys=("gaia", "ps1", "ztf"), bundle=bundle)

    # Source 10002 only fails IR confusion flags (2MASS d00 / WISE D000)
    assert res6.table.loc[1, "vetting_label"] != "CLEAN_CANDIDATE"
    assert res6.table.loc[1, "primary_failure_mode"] == "IR Confusion"
    assert res3.table.loc[1, "vetting_label"] == "CLEAN_CANDIDATE"
    assert res6.summary["clean_count"] < res3.summary["clean_count"]


def test_csv_vetting_and_cli(tmp_path: Path) -> None:
    bundle = _mock_bundle()
    cand_csv = tmp_path / "candidates.csv"
    pd.DataFrame(
        {
            "source_id": ["c1", "c2"],
            "ra": [29.4200, 29.4300],
            "dec": [37.7800, 37.7900],
            "anomaly_score": [0.91, 0.87],
        }
    ).to_csv(cand_csv, index=False)

    res = run_csv_vetting(pd.read_csv(cand_csv), bundle=bundle)
    assert len(res.table) == 2
    assert res.table.loc[0, "vetting_label"] == "CLEAN_CANDIDATE"
    assert res.table.loc[1, "vetting_label"] == "ARTIFACT_REJECTED"

    out_field = tmp_path / "out_field.csv"
    out_csv = tmp_path / "out_csv.csv"
    with patch("astrovet_6band.pipeline.fetch_field_catalogs", return_value=bundle), \
         patch("astrovet_6band.pipeline.fetch_csv_catalogs", return_value=bundle):
        rc1 = cli_main(["field", "--ra", "29.42", "--dec", "37.78", "--radius", "0.1", "--out", str(out_field), "--no-cache"])
        rc2 = cli_main(["csv", "--input", str(cand_csv), "--out", str(out_csv), "--no-cache"])
    assert rc1 == 0 and out_field.exists()
    assert rc2 == 0 and out_csv.exists()


def test_fastapi_endpoints() -> None:
    bundle = _mock_bundle()
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "astrovet-6band" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    with patch("astrovet_6band.pipeline.fetch_field_catalogs", return_value=bundle), \
         patch("astrovet_6band.pipeline.fetch_csv_catalogs", return_value=bundle):
        r_field = client.post("/api/vet/field", json={"ra": 29.42, "dec": 37.78, "radius": 0.1, "use_cache": False})
        assert r_field.status_code == 200
        data = r_field.json()
        assert data["summary"]["total_sources"] == 3

        csv_bytes = b"source_id,ra,dec\ns1,29.42,37.78\ns2,29.43,37.79\n"
        r_csv = client.post(
            "/api/vet/csv",
            files={"file": ("cands.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={"surveys": "gaia,ps1,ztf,twomass,allwise,sdss_galex", "use_cache": "false"},
        )
        assert r_csv.status_code == 200
        assert r_csv.json()["summary"]["total_sources"] == 2


def test_gaia_vizier_fallback_and_csv_5arcsec_match() -> None:
    viz_table = Table(
        {
            "Source": [1234567890, 9876543210],
            "RA_ICRS": [29.4200, 29.4200 + (3.2 / 3600.0) / np.cos(np.deg2rad(37.78))],
            "DE_ICRS": [37.7800, 37.7800],
            "pmRA": [1.2, 0.5],
            "pmDE": [-0.8, 0.1],
            "Plx": [2.1, 0.4],
            "RUWE": [1.02, 1.85],
            "Gmag": [16.5, 13.0],
            "FG": [1000.0, 5000.0],
            "e_FG": [2.0, 5.0],
            "BPmag": [16.9, 13.4],
            "RPmag": [16.0, 12.5],
            "E(BP/RP)": [1.19, 1.25],
        }
    )
    cfg = QueryConfig(use_cache=False, max_retries=0)
    with patch("astrovet_6band.queries.Gaia.launch_job", side_effect=RuntimeError("ESA timeout")), \
         patch("astroquery.vizier.VizierClass.query_region", return_value=[viz_table]):
        res = fetch_gaia_cone(29.42, 37.78, 0.015, cfg, cache=None)

    assert res.status == "ok"
    assert res.source == "vizier.I/355/gaiadr3"
    assert len(res.table) == 2
    assert np.isclose(res.table.loc[0, "phot_g_mean_flux_over_error"], 500.0)
    assert np.isclose(res.table.loc[0, "phot_bp_rp_excess_factor"], 1.19)

    # CSV crossmatch at 3.2" (> 1.5" but <= 15.0") should match the Gaia source
    cand_df = pd.DataFrame({"source_id": ["offset_star"], "ra": [29.4200 + (3.2 / 3600.0) / np.cos(np.deg2rad(37.78))], "dec": [37.7800]})
    bundle = MultiSurveyData(gaia=res)
    vet = run_csv_vetting(cand_df, enabled_surveys=("gaia",), config=cfg, bundle=bundle)
    assert np.isclose(vet.table.loc[0, "phot_g_mean_mag"], 13.0)
    assert vet.table.loc[0, "vetting_label"] != "CLEAN_CANDIDATE"

    # High-PM J2000 input coordinate (star moved ~160" in Dec from J2000 to J2016)
    pm_gaia = pd.DataFrame(
        {
            "source_id": ["4472832130942575872"],
            "ra": [269.4485],
            "dec": [4.7394],
            "pmra": [-801.55],
            "pmdec": [10362.4],  # +10.36"/yr -> dt=-16yr -> -165.8" = -0.04605 deg -> 4.69335
            "parallax": [546.98],
            "ruwe": [1.05],
            "phot_g_mean_mag": [8.19],
            "phot_g_mean_flux_over_error": [2500.0],
            "phot_bp_mean_mag": [9.79],
            "phot_rp_mean_mag": [6.98],
            "phot_bp_rp_excess_factor": [1.31],
        }
    )
    pm_cand = pd.DataFrame({"source_id": ["Barnard_J2000"], "ra": [269.4521], "dec": [4.6934]})
    pm_bundle = MultiSurveyData(gaia=SurveyFetchResult("gaia", pm_gaia, True, "mock"))
    pm_vet = run_csv_vetting(pm_cand, enabled_surveys=("gaia",), config=cfg, bundle=pm_bundle)
    assert pm_vet.table.loc[0, "gaia_matched"] == True
    assert np.isclose(pm_vet.table.loc[0, "phot_g_mean_mag"], 8.19)
    assert pm_vet.table.loc[0, "vetting_label"] == "ARTIFACT_REJECTED"

