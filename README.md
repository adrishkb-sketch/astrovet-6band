# astrovet-6band

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![GitHub](https://img.shields.io/badge/GitHub-adrishkb--sketch%2Fastrovet--6band-181717.svg)](https://github.com/adrishkb-sketch/astrovet-6band)

`astrovet-6band` is a Python package, CLI tool, and local web workbench for vetting astronomical point-source candidates across **6 public sky surveys** (Gaia DR3, Pan-STARRS1 DR2, ZTF DR24/DR22, 2MASS PSC, AllWISE, and SDSS DR16 / GALEX AIS). Given a sky cone (`RA, Dec, radius`) or an uploaded CSV of candidate coordinates, it cross-matches all available catalogs in parallel and caches results locally in SQLite and Parquet. Five deterministic checks flag astrometric blending, extended morphology, saturation or faint-end roll-off, prism excess / RUWE noise, and infrared confusion flags without penalizing stars that fall outside northern survey footprints. Each source receives a calibrated `0`–`1` reliability score, a vetting label, and its primary failure mode.

---

## Supported Surveys & Output Labels

### Integrated Surveys

| # | Survey | Wavelength Band | Epoch | Purpose |
|---|---|---|---|---|
| 1 | **Gaia DR3** | Optical (`G, BP, RP`) | J2016.0 | Anchor astrometry, proper motions, RUWE, dynamic range, and BP/RP excess diagnostics |
| 2 | **Pan-STARRS1 DR2** | Optical (`g, r`) | ~J2012.0 | Multi-epoch crowding check and PSF vs. Kron point-source morphology (`Dec >= -30°`) |
| 3 | **ZTF DR24 / DR22** | Time-domain Optical | J2018–2024 | Variability/observation counts and fallback magnitude baseline (`Dec >= -30°`) |
| 4 | **2MASS PSC** | Near-IR (`J, H, K`) | ~J2000.0 | Long-baseline proper-motion crowding and near-IR contamination flags |
| 5 | **AllWISE** | Mid-IR (`W1, W2`) | ~J2010.5 | Diffraction-spike, persistence, halo, and extended-source flags |
| 6 | **SDSS DR16 / GALEX AIS** | UV / Optical | J2000–2012 | Star/galaxy morphological classification and UV counterparts when in footprint |

### Contamination Checks

- `blending_risk`: Flags close neighbors by propagating Gaia J2016.0 proper motions back to Pan-STARRS1 (J2012.0) and 2MASS (J2000.0) epochs.
- `morphology_risk`: Detects resolved galaxies or extended blends using Pan-STARRS1 PSF-minus-Kron differences, AllWISE extended flags, and SDSS star/galaxy class.
- `dynamic_range_risk`: Flags bright-end saturation (`G < 13.5`), faint sky-noise floor (`G > 19.5`), and low flux signal-to-noise.
- `bp_rp_ruwe_risk`: Captures Gaia BP/RP prism background excess and elevated astrometric `ruwe > 1.4`.
- `ir_confusion_risk`: Parses 2MASS and AllWISE confusion, diffraction-spike, persistence, and halo quality flags.

### Output Labels

| Label | Reliability Score | Meaning |
|---|---|---|
| `CLEAN_CANDIDATE` | `>= 0.75` | Clean point source with low multi-survey contamination risk |
| `BORDERLINE_REVIEW` | `0.45 – 0.75` | Moderate warning flag; review before spectroscopic follow-up |
| `ARTIFACT_REJECTED` | `< 0.45` | High-confidence instrumental, blending, or morphological artifact |

---

## Installation & Quickstart

Requires **Python 3.10+**. Clone the repository, create a virtual environment, and install the package in editable mode:

```bash
git clone https://github.com/adrishkb-sketch/astrovet-6band.git
cd astrovet-6band
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Verify the installation by running the test suite:

```bash
pytest -q
```

*(For runtime-only usage without test dependencies, `pip install -e .` is sufficient.)*

---

## How to Use

### Localhost Web Workbench

Launch the FastAPI server from the repository root:

```bash
uvicorn astrovet_6band.app:app --reload --port 8000
```

*(Or via the CLI wrapper: `astrovet serve --port 8000`.)*

Open **http://127.0.0.1:8000** in your browser:

- **Sky Cone Presets:** Run one-click benchmarks for **NGC 752 (`29.42, 37.78, 0.5°`)** or the **High-Latitude Control Field (`180.0, 60.0, 0.5°`)**, or enter any custom `RA`, `Dec`, and `Radius`.
- **Candidate CSV Upload:** Drag and drop any CSV containing `ra` and `dec` columns (plus optional `source_id` and `anomaly_score`) to vet custom candidate lists.
- **Survey Toggles:** Toggle any combination of the 6 surveys (`All 6 Surveys` vs. `3-Survey Optical`) to inspect how rejection counts and failure modes shift across the same targets.
- **Interactive Inspection & Export:** Explore the *Reliability vs. Gaia G* and *Failure Mode Breakdown* plots, filter/sort the table with direct **Aladin Lite**, **SIMBAD**, and **VizieR** links, and export results as CSV or JSON.

### Command-Line Interface (CLI)

**Vet a sky cone:**

```bash
astrovet field --ra 29.42 --dec 37.78 --radius 0.5 --out ngc752.csv
```

**Vet a custom candidate CSV:**

```bash
astrovet csv --input candidates.csv --out vetted.csv
```

**Filter active surveys or bypass the local cache:**

```bash
astrovet field \
  --ra 29.42 --dec 37.78 --radius 0.5 \
  --surveys gaia,ps1,ztf \
  --no-cache \
  --out ngc752_optical3.csv
```

---

## Repository Layout

```text
astrovet-6band/
├── LICENSE
├── README.md
├── pyproject.toml
├── src/astrovet_6band/
│   ├── __init__.py
│   ├── app.py          # FastAPI backend & export endpoints
│   ├── cache.py        # Thread-safe SQLite + Parquet query cache
│   ├── cli.py          # `astrovet` CLI (field, csv, serve)
│   ├── config.py       # Survey constants, weights, and thresholds
│   ├── metrics.py      # 5 deterministic contamination metrics
│   ├── pipeline.py     # Field & CSV vetting orchestrator
│   ├── queries.py      # Parallel 6-survey fetchers with fallbacks
│   └── scorer.py       # Footprint-aware dynamic scoring & labeling
├── web/
│   └── index.html      # Single-page Vanilla JS / HTML5 Canvas UI
├── scripts/
│   └── generate_paper_assets.py
└── tests/
    ├── test_api_and_cli.py
    └── test_metrics_and_scorer.py
```

---

## License & Citation

Released under the [MIT License](LICENSE) — Copyright (c) 2026 **Adrish Kumar Banerjee** ([ORCID: 0009-0002-1494-5120](https://orcid.org/0009-0002-1494-5120)).

```bibtex
@software{banerjee_2026_astrovet6band,
  author       = {Banerjee, Adrish Kumar},
  title        = {{astrovet-6band: Multi-Survey Photometric and Astrometric Outlier-Vetting Engine}},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/adrishkb-sketch/astrovet-6band}
}
```
