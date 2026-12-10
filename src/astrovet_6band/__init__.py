"""astrovet-6band: Multi-survey photometric and astrometric outlier-vetting engine."""

from __future__ import annotations

import os
import ssl
from pathlib import Path

__version__ = "0.1.0"


def _ensure_ssl_ca_bundle() -> None:
    """Populate SSL_CERT_FILE from certifi if Python's OpenSSL default CA is missing."""
    if not os.environ.get("SSL_CERT_FILE") and ssl.get_default_verify_paths().cafile is None:
        try:
            import certifi

            ca_path = certifi.where()
            if Path(ca_path).exists():
                os.environ["SSL_CERT_FILE"] = ca_path
        except Exception:
            if Path("/etc/ssl/cert.pem").exists():
                os.environ["SSL_CERT_FILE"] = "/etc/ssl/cert.pem"


_ensure_ssl_ca_bundle()

from .pipeline import VettingResult, run_csv_vetting, run_field_vetting  # noqa: E402

__all__ = [
    "__version__",
    "VettingResult",
    "run_field_vetting",
    "run_csv_vetting",
]
