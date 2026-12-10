# astrovet-6band — Multi-Survey Photometric & Astrometric Outlier Vetting Engine

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)

**`astrovet-6band`** is a reproducible, physics-aware multi-survey outlier-vetting engine designed to separate genuine astrophysical anomalies from photometric and astrometric artifacts across **6 public astronomical catalogs**. It provides a Python API, a fast CLI (`astrovet`), a local SQLite/Parquet query cache, and a lightweight FastAPI web workbench.

---

## Overview & 6 Integrated Surveys

Machine-learning anomaly detection pipelines applied to large sky surveys frequently surface false-positive outliers driven by instrumental or blending systematics—such as unresolved proper-motion blends, extended background galaxies misclassified as stars, bright-end detector saturation, faint sky-noise roll-offs, BP/RP prism contamination, and infrared diffraction spikes or persistence artifacts.

`astrovet-6band` cross-matches either a sky cone (`RA, Dec, radius`) or an uploaded candidate CSV (`source_id, ra, dec`) across six complementary multi-epoch, multi-wavelength surveys in parallel:

| # | Survey / Catalog | Wavelength Regime | Mean Epoch | Query Backend (with Automatic Fallback) | Extracted Diagnostics |
|---|---|---|---|---|---|
| 1 | **Gaia DR3** (`gaiadr3.gaia_source`) | Optical (`G, BP, RP`) | J2016.0 | `astroquery.gaia` TAP | `ra, dec, pmra, pmdec, parallax, ruwe, phot_g_mean_mag, phot_g_mean_flux_over_error, phot_bp_mean_mag, phot_rp_mean_mag, phot_bp_rp_excess_factor` |
| 2 | **Pan-STARRS1 DR2** (`mean`) | Optical (`g, r`) | ~J2012.0 | MAST PS1 DR2 API / `astroquery.mast.Catalogs` | `raMean, decMean, nDetections, gMeanPSFMag, gMeanKronMag, rMeanPSFMag, rMeanKronMag` (`Dec >= -30°`) |
| 3 | **ZTF DR24 / DR22** (`ztf_objects_dr24`) | Time-domain Optical | J2018–2024 | `astroquery.ipac.irsa` TAP (`dr24` → `dr22`) | `oid, ra, dec, nobs, ngoodobs, medianmag, magrms` (`Dec >= -30°`) |
| 4 | **2MASS PSC** (`II/246/out`) | Near-IR (`J, H, K`) | ~J2000.0 | `astroquery.vizier` / IRSA `fp_psc` | `RAJ2000, DEJ2000, Jmag, Hmag, Kmag, Qflg, Cflg` |
| 5 | **AllWISE** (`II/328/allwise`) | Mid-IR (`W1, W2`) | ~J2010.5 | `astroquery.vizier` / IRSA `allwise_p3as_psd` | `RAJ2000, DEJ2000, W1mag, W2mag, ccf, ext_flg` |
| 6 | **SDSS DR16/DR17 & GALEX AIS** (`V/154/sdss16`, `II/335/galex_ais`) | UV / Optical | J2000–2012 | `astroquery.vizier` / SDSS SkyServer DR17 & MAST GALEX | SDSS morphological class `cl` (`6`=star, `3`=galaxy), `gmag, rmag, imag`; GALEX `FUVmag, NUVmag` |

---

## The 5 Deterministic Vetting Checks & Scoring

Each candidate is evaluated by five deterministic, physics-aware risk metrics in `[0, 1]` (implemented in [`src/astrovet_6band/metrics.py`](src/astrovet_6band/metrics.py) and [`src/astrovet_6band/scorer.py`](src/astrovet_6band/scorer.py)):

1. **Multi-Epoch Proper-Motion Blending Index (`blending_risk`, weight `0.24`)**
   Propagates Gaia J2016.0 positions on the celestial unit sphere using `(pmra, pmdec)` backward to Pan-STARRS1 (~J2012.0, $\Delta t = -4\text{ yr}$) and 2MASS (~J2000.0, $\Delta t = -16\text{ yr}$), and measures the tightest 2nd-nearest-neighbor angular crowding across epochs via a haversine `BallTree`.
2. **PSF-vs-Aperture & Extended-Source Morphology Risk (`morphology_risk`, weight `0.22`)**
   Combines Pan-STARRS1 mean PSF–Kron magnitude residuals ($\frac{1}{2}(|g_{\text{PSF}} - g_{\text{Kron}}| + |r_{\text{PSF}} - r_{\text{Kron}}|)$), AllWISE extended-source flag (`ext_flg`), and SDSS morphological type (`cl == 3` galaxy vs. `cl == 6` star).
3. **Dynamic Range & Saturation Roll-off Risk (`dynamic_range_risk`, weight `0.16`)**
   Flags Gaia bright-end detector saturation ($G < 13.5$), faint sky-noise floor ($G > 19.5$), and degraded flux SNR ($\text{flux\_over\_error} < 50$), falling back to ZTF `medianmag` bounds if Gaia is disabled.
4. **Prism Excess & Astrometric RUWE Noise Risk (`bp_rp_ruwe_risk`, weight `0.22`)**
   Computes the color-corrected Gaia DR3 BP/RP flux excess residual $C^* = C - C_{\text{exp}}(G_{\text{BP}} - G_{\text{RP}})$ using the Riello et al. (2021, Eq. 6) polynomial locus, and combines $|C^*|$ with astrometric `ruwe > 1.4` via noisy-OR: $1 - (1 - r_{C^*})(1 - r_{\text{RUWE}})$.
5. **IR/Catalog Confusion Flag Risk (`ir_confusion_risk`, weight `0.16`)**
   Parses 2MASS `Cflg` / `Qflg` and AllWISE `ccf` strings, distinguishing uppercase spurious artifact flags (`D`, `P`, `H`, `O` in W1/W2) from lowercase possible-contamination halo warnings (`d`, `p`, `h`, `o`).

### Dynamic Footprint Re-Weighting & Calibration

Surveys outside their footprint (e.g., `Dec < -30°` for Pan-STARRS1 and ZTF, `Dec < -25°` or unimaged fields for SDSS) or toggled off by the user are **not penalized**. Instead, weights are re-normalized over the active checks $k \in \mathcal{A}$:

$$\tilde{w}_k = \frac{w_k}{\sum_{j \in \mathcal{A}} w_j}, \qquad \bar{r} = \sum_{k \in \mathcal{A}} \tilde{w}_k r_k, \qquad r_{\max} = \max_{k \in \mathcal{A}} r_k$$

$$\text{contamination\_prob} = \mathrm{clip}\!\left(0.38\,\bar{r} + 0.62\,r_{\max},\; 0,\; 1\right), \qquad \text{reliability\_score} = 1 - \text{contamination\_prob}$$

Sources are assigned a `vetting_label` and `primary_failure_mode` (the dominant risk driver for flagged targets, or `"None"` for clean sources):

| Vetting Label | Reliability Score Range | Interpretation |
|---|---|---|
| `CLEAN_CANDIDATE` | $\ge 0.75$ | High-purity point source free of multi-survey systematics |
| `BORDERLINE_REVIEW` | $0.45 \le \text{score} < 0.75$ | Moderate risk flag; inspect before spectroscopic follow-up |
| `ARTIFACT_REJECTED` | $< 0.45$ | Severe blend, saturation, astrometric noise, extended morphology, or IR confusion |

---

## System Requirements & Local Installation

- **Python:** `3.10+` (tested on Python 3.13)
- **Core Dependencies:** `astropy`, `astroquery`, `pyvo`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `fastapi`, `uvicorn`, `python-multipart`

Clone the repository and install in editable mode inside a virtual environment:

```bash
git clone https://github.com/adrishkb-sketch/astrovet-6band.git
cd astrovet-6band
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

*(Optional, to include `pytest` and `httpx` for running the test suite: `pip install -e ".[dev]"`.)*

---

## How to Run on Localhost (Web Workbench)

Start the FastAPI web server from the repository root:

```bash
uvicorn astrovet_6band.app:app --reload --port 8000
```

*(Alternatively, launch via the CLI wrapper: `astrovet serve --port 8000 --reload`.)*

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser:

1. **Choose Input Mode:**
   - **Sky Cone Benchmark tab:** Click a one-click preset—**NGC 752 Open Cluster `[29.42, 37.78, 0.5°]`** or **High-Latitude Control Field `[180.0, 60.0, 0.5°]`**—or enter custom `RA (deg)`, `Dec (deg)`, and `Radius (deg)`.
   - **Upload Candidate CSV tab:** Drag and drop (or browse for) any CSV containing `ra` and `dec` columns (plus optional `source_id` and `anomaly_score`).
2. **Toggle Surveys:** Use the 6 survey checkboxes (`Gaia DR3`, `Pan-STARRS1`, `ZTF DR24`, `2MASS`, `AllWISE`, `SDSS/GALEX`) or the quick **All 6 Surveys** / **3-Survey Optical** buttons to compare rejection rates across the same sample (cached locally in `cache/` for sub-second re-scoring).
3. **Inspect Plots & Source Table:** Review the 4 summary KPI cards, the **Reliability Score vs. Gaia G Magnitude** scatter plot (highlighting $G < 13.5$ saturation and $G > 19.5$ faint roll-off), and the **Rejection Breakdown by Failure Mode** bar chart. Filter, search, or sort the table and open any row directly in **Aladin Lite**, **SIMBAD**, or **VizieR**.
4. **Export Results:** Click **Export Vetted CSV** (`astrovet_vetted.csv`) or **Export Benchmark JSON** (`astrovet_benchmark.json`).

---

## Command-Line Interface (CLI) Usage

The `astrovet` CLI provides `field`, `csv`, and `serve` subcommands (`src/astrovet_6band/cli.py`):

**1. Sky Cone Benchmark (`astrovet field`):**
```bash
astrovet field --ra 29.42 --dec 37.78 --radius 0.5 --out ngc752.csv
```

With optional summary JSON and custom survey subset (e.g., 3-survey optical comparison):
```bash
astrovet field \
  --ra 29.42 --dec 37.78 --radius 0.5 \
  --surveys gaia,ps1,ztf \
  --summary-json ngc752_3band_summary.json \
  --out ngc752_3band.csv
```

**2. Batch CSV Vetting (`astrovet csv`):**
```bash
astrovet csv --input candidates.csv --out vetted.csv
```

Pass `--no-cache` to bypass the SQLite/Parquet cache in `cache/` or `--cache-dir <path>` to specify a custom cache directory.

---

## Reproducing Benchmark Results & Figures

Run the standalone reproducibility script to execute the NGC 752 benchmark (`RA=29.42°, Dec=37.78°, r=0.5°`, comparing 6-survey vs. 3-survey optical vetting on $N = 3{,}000$ Gaia DR3 sources) and regenerate all publication assets:

```bash
python3 scripts/generate_paper_assets.py
```

This generates `architecture_diagram.pdf`, `architecture_diagram.png`, `benchmark_charts.png`, and `ngc752_benchmark_summary.json` locally inside `paper_assets/` (gitignored by default).

### Running the Unit Test Suite

```bash
pytest -q
```

---

## Repository Structure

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
│   ├── config.py       # Survey definitions, weights, and thresholds
│   ├── metrics.py      # 5 deterministic contamination metrics
│   ├── pipeline.py     # End-to-end field & CSV vetting orchestrator
│   ├── queries.py      # Parallel 6-survey fetchers with fallbacks
│   └── scorer.py       # Footprint-aware dynamic scoring & labeling
├── web/
│   └── index.html      # Single-page Vanilla JS / HTML5 Canvas workbench
├── scripts/
│   └── generate_paper_assets.py
└── tests/
    ├── test_api_and_cli.py
    └── test_metrics_and_scorer.py
```

---

## Citation & Author

**Author:** Adrish Kumar Banerjee ([ORCID: 0009-0002-1494-5120](https://orcid.org/0009-0002-1494-5120))  
Department of Information Technology, Government College of Engineering and Ceramic Technology, Kolkata, India

If you use `astrovet-6band` in your research, please cite the software repository / Zenodo archive and accompanying *Research Notes of the AAS* (*RNAAS*) software note:

```bibtex
@software{banerjee_2026_astrovet6band,
  author       = {Banerjee, Adrish Kumar},
  title        = {{astrovet-6band: A Multi-Survey Photometric and Astrometric Outlier-Vetting Engine}},
  year         = {2026},
  version      = {0.1.0},
  publisher    = {GitHub / Zenodo},
  doi          = {10.5281/zenodo.XXXXXXX},
  url          = {https://github.com/adrishkb-sketch/astrovet-6band}
}

@article{banerjee_2026_rnaas,
  author       = {Banerjee, Adrish Kumar},
  title        = {{astrovet-6band: Reproducible Six-Survey Outlier Vetting for Astronomical Anomaly Pipelines}},
  journal      = {Research Notes of the AAS},
  year         = {2026},
  note         = {In preparation}
}
```
