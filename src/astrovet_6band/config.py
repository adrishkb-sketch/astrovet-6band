"""Configuration constants, survey definitions, and scoring defaults for astrovet-6band."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

ALL_SURVEYS: Final[tuple[str, ...]] = (
    "gaia",
    "ps1",
    "ztf",
    "twomass",
    "allwise",
    "sdss_galex",
)

SURVEY_DISPLAY_NAMES: Final[dict[str, str]] = {
    "gaia": "Gaia DR3",
    "ps1": "Pan-STARRS1",
    "ztf": "ZTF DR24",
    "twomass": "2MASS",
    "allwise": "AllWISE",
    "sdss_galex": "SDSS/GALEX",
}

RISK_METRIC_KEYS: Final[tuple[str, ...]] = (
    "blending_risk",
    "morphology_risk",
    "dynamic_range_risk",
    "bp_rp_ruwe_risk",
    "ir_confusion_risk",
)

FAILURE_MODE_LABELS: Final[dict[str, str]] = {
    "blending_risk": "Blending",
    "morphology_risk": "PSF/Kron Morphology",
    "dynamic_range_risk": "Dynamic Range",
    "bp_rp_ruwe_risk": "BP/RP-RUWE",
    "ir_confusion_risk": "IR Confusion",
}

DEFAULT_RISK_WEIGHTS: Final[dict[str, float]] = {
    "blending_risk": 0.24,
    "morphology_risk": 0.22,
    "dynamic_range_risk": 0.16,
    "bp_rp_ruwe_risk": 0.22,
    "ir_confusion_risk": 0.16,
}

# Cross-match radii in arcseconds for associating counterparts to Gaia/input positions.
CROSSMATCH_RADIUS_ARCSEC: Final[dict[str, float]] = {
    "gaia": 1.5,
    "gaia_csv": 15.0,
    "ps1": 1.5,
    "ztf": 1.5,
    "twomass": 2.0,
    "allwise": 2.5,
    "allwise_csv": 6.0,
    "sdss": 1.5,
    "galex": 3.0,
}

# Approximate survey footprint Declination limits (degrees).
PS1_MIN_DEC_DEG: Final[float] = -30.0
ZTF_MIN_DEC_DEG: Final[float] = -30.0
SDSS_MIN_DEC_DEG: Final[float] = -25.0

# Reliability thresholds.
CLEAN_THRESHOLD: Final[float] = 0.75
BORDERLINE_THRESHOLD: Final[float] = 0.45

# Default cache directory relative to current working directory.
DEFAULT_CACHE_DIR: Final[Path] = Path("cache")


@dataclass(frozen=True)
class QueryConfig:
    """Configuration for catalog query execution and caching."""

    cache_dir: Path = DEFAULT_CACHE_DIR
    use_cache: bool = True
    timeout_sec: float = 45.0
    max_retries: int = 2
    retry_backoff_sec: float = 1.5
    max_gaia_rows: int = 5000
    max_workers: int = 6

