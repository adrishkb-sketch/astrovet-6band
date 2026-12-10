"""End-to-end multi-survey vetting orchestration for sky cones and CSV candidate lists."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .cache import CatalogCache
from .config import ALL_SURVEYS, FAILURE_MODE_LABELS, QueryConfig
from .metrics import compute_all_metrics
from .queries import (
    MultiSurveyData,
    build_crossmatched_table,
    fetch_csv_catalogs,
    fetch_field_catalogs,
)
from .scorer import score_candidates


@dataclass
class VettingResult:
    """Complete output of an astrovet-6band vetting run."""

    table: pd.DataFrame
    summary: dict[str, Any]
    survey_status: dict[str, dict[str, Any]]
    bundle: MultiSurveyData

    def to_json_dict(self) -> dict[str, Any]:
        """Serialize summary, survey status, and rows with JSON-safe nulls."""
        clean_df = self.table.replace([np.inf, -np.inf], np.nan)
        records = clean_df.where(pd.notna(clean_df), None).to_dict(orient="records")
        # Ensure Python primitives (no numpy scalars)
        safe_records: list[dict[str, Any]] = []
        for row in records:
            safe_row: dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, (np.integer,)):
                    safe_row[k] = int(v)
                elif isinstance(v, (np.floating,)):
                    safe_row[k] = None if np.isnan(v) else float(v)
                elif isinstance(v, (np.bool_,)):
                    safe_row[k] = bool(v)
                else:
                    safe_row[k] = v
            safe_records.append(safe_row)

        return {
            "summary": self.summary,
            "survey_status": self.survey_status,
            "sources": safe_records,
        }


def normalize_enabled_surveys(enabled_surveys: Iterable[str] | None) -> set[str]:
    """Validate and normalize survey identifiers."""
    if enabled_surveys is None:
        return set(ALL_SURVEYS)
    normalized = {str(s).strip().lower() for s in enabled_surveys if str(s).strip()}
    valid = normalized & set(ALL_SURVEYS)
    return valid if valid else set(ALL_SURVEYS)


def _compute_summary(
    scored_df: pd.DataFrame,
    enabled_surveys: set[str],
    query_mode: str,
    elapsed_sec: float,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute aggregate KPIs and failure-mode counts."""
    n = int(len(scored_df))
    if n == 0:
        summary: dict[str, Any] = {
            "query_mode": query_mode,
            "total_sources": 0,
            "clean_count": 0,
            "borderline_count": 0,
            "rejected_count": 0,
            "clean_pct": 0.0,
            "borderline_pct": 0.0,
            "rejected_pct": 0.0,
            "mean_reliability_score": 0.0,
            "failure_mode_counts": {lbl: 0 for lbl in FAILURE_MODE_LABELS.values()},
            "enabled_surveys": sorted(enabled_surveys),
            "elapsed_sec": round(elapsed_sec, 3),
        }
        if extra_meta:
            summary.update(extra_meta)
        return summary

    labels = scored_df["vetting_label"]
    clean_count = int((labels == "CLEAN_CANDIDATE").sum())
    borderline_count = int((labels == "BORDERLINE_REVIEW").sum())
    rejected_count = int((labels == "ARTIFACT_REJECTED").sum())
    mean_rel = float(pd.to_numeric(scored_df["reliability_score"], errors="coerce").mean())

    flagged = scored_df[scored_df["vetting_label"] != "CLEAN_CANDIDATE"]
    mode_counts = {lbl: 0 for lbl in FAILURE_MODE_LABELS.values()}
    for mode in flagged["primary_failure_mode"].tolist():
        if mode in mode_counts:
            mode_counts[mode] += 1

    summary = {
        "query_mode": query_mode,
        "total_sources": n,
        "clean_count": clean_count,
        "borderline_count": borderline_count,
        "rejected_count": rejected_count,
        "clean_pct": round(100.0 * clean_count / n, 2),
        "borderline_pct": round(100.0 * borderline_count / n, 2),
        "rejected_pct": round(100.0 * rejected_count / n, 2),
        "mean_reliability_score": round(mean_rel, 4),
        "failure_mode_counts": mode_counts,
        "enabled_surveys": sorted(enabled_surveys),
        "elapsed_sec": round(elapsed_sec, 3),
    }
    if extra_meta:
        summary.update(extra_meta)
    return summary


def run_field_vetting(
    ra: float,
    dec: float,
    radius_deg: float,
    enabled_surveys: Iterable[str] | None = None,
    config: QueryConfig | None = None,
    cache: CatalogCache | None = None,
    bundle: MultiSurveyData | None = None,
) -> VettingResult:
    """Query a sky cone across up to 6 surveys and compute vetting scores."""
    t0 = time.perf_counter()
    cfg = config or QueryConfig()
    surveys = normalize_enabled_surveys(enabled_surveys)

    # Always fetch Gaia DR3 as the sky-cone anchor list so toggling Gaia on/off
    # evaluates the exact same target sample cleanly.
    fetch_surveys = set(surveys) | {"gaia"}
    active_bundle = bundle or fetch_field_catalogs(
        ra=ra,
        dec=dec,
        radius_deg=radius_deg,
        enabled_surveys=fetch_surveys,
        config=cfg,
        cache=cache,
    )

    if active_bundle.gaia is not None and len(active_bundle.gaia.table) > 0:
        base_df = active_bundle.gaia.table.copy()
        is_gaia_base = True
    elif active_bundle.ps1 is not None and len(active_bundle.ps1.table) > 0:
        ps1_df = active_bundle.ps1.table.copy()
        base_df = pd.DataFrame(
            {
                "source_id": [f"ps1_{i+1}" for i in range(len(ps1_df))],
                "ra": ps1_df["raMean"],
                "dec": ps1_df["decMean"],
            }
        )
        is_gaia_base = False
    else:
        base_df = pd.DataFrame(columns=["source_id", "ra", "dec"])
        is_gaia_base = True

    merged = build_crossmatched_table(base_df, active_bundle, is_gaia_base=is_gaia_base)
    metrics_out = compute_all_metrics(
        merged,
        gaia_ref=active_bundle.gaia.table if active_bundle.gaia is not None else None,
        ps1_catalog=active_bundle.ps1.table if active_bundle.ps1 is not None else None,
        twomass_catalog=active_bundle.twomass.table if active_bundle.twomass is not None else None,
        enabled_surveys=surveys,
    )
    scored = score_candidates(
        metrics_out.table,
        query_mode="field",
        gaia_enabled=("gaia" in surveys),
    )

    elapsed = time.perf_counter() - t0
    summary = _compute_summary(
        scored,
        surveys,
        query_mode="field",
        elapsed_sec=elapsed,
        extra_meta={"ra": ra, "dec": dec, "radius_deg": radius_deg},
    )
    return VettingResult(
        table=scored,
        summary=summary,
        survey_status=active_bundle.summary_dict(),
        bundle=active_bundle,
    )


def prepare_candidates_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize uploaded CSV columns into standard candidate schema."""
    renamed = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in {"ra", "ra_deg", "raj2000", "ra_icrs"} and "ra" not in renamed.values():
            renamed[col] = "ra"
        elif low in {"dec", "dec_deg", "dej2000", "de_icrs"} and "dec" not in renamed.values():
            renamed[col] = "dec"
        elif low in {"source_id", "id", "target_id", "name"} and "source_id" not in renamed.values():
            renamed[col] = "source_id"
        elif low in {"anomaly_score", "ml_score", "score"} and "anomaly_score" not in renamed.values():
            renamed[col] = "anomaly_score"

    out = df.rename(columns=renamed).copy()
    if "ra" not in out.columns or "dec" not in out.columns:
        raise ValueError("Candidate CSV must contain 'ra' and 'dec' columns.")

    out["ra"] = pd.to_numeric(out["ra"], errors="coerce")
    out["dec"] = pd.to_numeric(out["dec"], errors="coerce")
    out = out.dropna(subset=["ra", "dec"]).reset_index(drop=True)

    if "source_id" not in out.columns:
        out["source_id"] = [f"cand_{i + 1:04d}" for i in range(len(out))]
    else:
        out["source_id"] = out["source_id"].astype(str)

    return out


def run_csv_vetting(
    candidates_df: pd.DataFrame,
    enabled_surveys: Iterable[str] | None = None,
    config: QueryConfig | None = None,
    cache: CatalogCache | None = None,
    bundle: MultiSurveyData | None = None,
) -> VettingResult:
    """Cross-match and vet an uploaded table of candidate stars."""
    t0 = time.perf_counter()
    cfg = config or QueryConfig()
    surveys = normalize_enabled_surveys(enabled_surveys)
    base_df = prepare_candidates_dataframe(candidates_df)

    fetch_surveys = set(surveys) | {"gaia"}
    active_bundle = bundle or fetch_csv_catalogs(
        candidates_df=base_df,
        enabled_surveys=fetch_surveys,
        config=cfg,
        cache=cache,
    )

    merged = build_crossmatched_table(base_df, active_bundle, is_gaia_base=False)
    metrics_out = compute_all_metrics(
        merged,
        gaia_ref=active_bundle.gaia.table if active_bundle.gaia is not None else None,
        ps1_catalog=active_bundle.ps1.table if active_bundle.ps1 is not None else None,
        twomass_catalog=active_bundle.twomass.table if active_bundle.twomass is not None else None,
        enabled_surveys=surveys,
    )
    scored = score_candidates(
        metrics_out.table,
        query_mode="csv",
        gaia_enabled=("gaia" in surveys),
    )

    elapsed = time.perf_counter() - t0
    summary = _compute_summary(
        scored,
        surveys,
        query_mode="csv",
        elapsed_sec=elapsed,
    )
    return VettingResult(
        table=scored,
        summary=summary,
        survey_status=active_bundle.summary_dict(),
        bundle=active_bundle,
    )

