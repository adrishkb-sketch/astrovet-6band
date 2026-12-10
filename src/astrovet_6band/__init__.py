"""astrovet-6band: Multi-survey photometric and astrometric outlier-vetting engine."""

__version__ = "0.1.0"

from .pipeline import VettingResult, run_csv_vetting, run_field_vetting

__all__ = [
    "__version__",
    "VettingResult",
    "run_field_vetting",
    "run_csv_vetting",
]

