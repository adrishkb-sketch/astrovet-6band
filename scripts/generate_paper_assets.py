"""Generate publication-ready architecture diagram and NGC 752 benchmark charts.

Usage:
    python scripts/generate_paper_assets.py
    python scripts/generate_paper_assets.py --radius 0.25
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

from astrovet_6band.cache import CatalogCache
from astrovet_6band.config import ALL_SURVEYS, FAILURE_MODE_LABELS, QueryConfig
from astrovet_6band.pipeline import run_field_vetting


def generate_architecture_diagram(out_dir: Path) -> tuple[Path, Path]:
    """Create single-column RNAAS horizontal architecture diagram (PDF + 300 DPI PNG)."""
    fig, ax = plt.subplots(figsize=(3.55, 1.45), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.1)
    ax.axis("off")

    boxes = [
        {
            "x": 0.10,
            "w": 2.15,
            "title": "Input Coordinates /\nML Candidates",
            "body": "Sky Cone (RA, Dec)\nor Candidate CSV\n(source_id, ra, dec)",
            "face": "#eff6ff",
            "edge": "#1d4ed8",
        },
        {
            "x": 2.60,
            "w": 2.30,
            "title": "6-Survey TAP/VizieR\nCross-Match",
            "body": "Gaia DR3 · PS1 DR2\nZTF DR24 · 2MASS\nAllWISE · SDSS/GALEX",
            "face": "#f0fdf4",
            "edge": "#15803d",
        },
        {
            "x": 5.25,
            "w": 2.35,
            "title": "5 Physics & Catalog\nVetting Checks",
            "body": "PM Blend · PSF/Kron\nDyn. Range · RUWE/C*\nIR Confusion Flags",
            "face": "#fffbeb",
            "edge": "#b45309",
        },
        {
            "x": 7.95,
            "w": 1.95,
            "title": "Calibrated Score &\nClean Sample",
            "body": "Reliability [0, 1]\nFailure Mode\nVetted CSV / JSON",
            "face": "#fef2f2",
            "edge": "#b91c1c",
        },
    ]

    for idx, b in enumerate(boxes):
        patch = FancyBboxPatch(
            (b["x"], 0.55),
            b["w"],
            3.15,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            facecolor=b["face"],
            edgecolor=b["edge"],
            linewidth=0.95,
        )
        ax.add_patch(patch)
        cx = b["x"] + b["w"] / 2.0
        ax.text(
            cx,
            3.42,
            b["title"],
            ha="center",
            va="top",
            fontsize=4.6,
            fontweight="bold",
            color=b["edge"],
            linespacing=1.18,
            family="sans-serif",
        )
        ax.text(
            cx,
            1.45,
            b["body"],
            ha="center",
            va="center",
            fontsize=4.0,
            color="#0f172a",
            linespacing=1.32,
            family="sans-serif",
        )
        if idx < len(boxes) - 1:
            next_b = boxes[idx + 1]
            arrow = FancyArrowPatch(
                (b["x"] + b["w"] + 0.06, 2.12),
                (next_b["x"] - 0.06, 2.12),
                arrowstyle="-|>",
                mutation_scale=6.5,
                linewidth=0.9,
                color="#334155",
            )
            ax.add_patch(arrow)

    ax.text(
        5.0,
        0.16,
        "astrovet-6band: Footprint-aware SQLite/Parquet cached vetting pipeline",
        ha="center",
        va="center",
        fontsize=4.2,
        color="#475569",
        style="italic",
    )

    pdf_path = out_dir / "architecture_diagram.pdf"
    png_path = out_dir / "architecture_diagram.png"
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def generate_benchmark_charts(
    out_dir: Path,
    ra: float = 29.42,
    dec: float = 37.78,
    radius_deg: float = 0.5,
) -> tuple[Path, dict]:
    """Run NGC 752 6-survey vs 3-survey benchmark and render multi-panel validation chart."""
    cfg = QueryConfig(cache_dir=Path("cache"), use_cache=True, max_gaia_rows=3000)
    cache = CatalogCache(cfg.cache_dir)

    res6 = run_field_vetting(
        ra=ra,
        dec=dec,
        radius_deg=radius_deg,
        enabled_surveys=ALL_SURVEYS,
        config=cfg,
        cache=cache,
    )
    # Re-use cached bundle to compare 3-survey optical-only vetting on exact same targets
    res3 = run_field_vetting(
        ra=ra,
        dec=dec,
        radius_deg=radius_deg,
        enabled_surveys=("gaia", "ps1", "ztf"),
        config=cfg,
        cache=cache,
        bundle=res6.bundle,
    )

    df6 = res6.table
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Reliability vs Gaia G mag
    ax = axes[0, 0]
    color_map = {
        "CLEAN_CANDIDATE": ("#15803d", "Clean (≥ 0.75)"),
        "BORDERLINE_REVIEW": ("#b45309", "Borderline (0.45–0.75)"),
        "ARTIFACT_REJECTED": ("#b91c1c", "Rejected (< 0.45)"),
    }
    for lbl, (col, title) in color_map.items():
        sub = df6[df6["vetting_label"] == lbl]
        g = pd.to_numeric(sub["phot_g_mean_mag"], errors="coerce")
        rel = pd.to_numeric(sub["reliability_score"], errors="coerce")
        m = np.isfinite(g) & np.isfinite(rel)
        ax.scatter(g[m], rel[m], s=10, alpha=0.65, color=col, label=f"{title} (n={int(m.sum())})", edgecolors="none")

    ax.axvspan(8.0, 13.5, color="#ef4444", alpha=0.08, label="Bright Saturation (G < 13.5)")
    ax.axvspan(19.5, 22.5, color="#f97316", alpha=0.08, label="Faint Noise Floor (G > 19.5)")
    ax.axhline(0.75, color="#15803d", linestyle="--", linewidth=0.9)
    ax.axhline(0.45, color="#b91c1c", linestyle="--", linewidth=0.9)
    ax.set_xlim(max(9.0, float(np.nanmin(df6["phot_g_mean_mag"]) - 0.5)) if len(df6) else 9.0, 21.8)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Gaia DR3 G Magnitude")
    ax.set_ylabel("Reliability Score")
    ax.set_title("A. Reliability Score vs. Gaia G Magnitude (NGC 752)", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Failure Mode Breakdown
    ax = axes[0, 1]
    modes = list(FAILURE_MODE_LABELS.values())
    counts = [res6.summary["failure_mode_counts"].get(m, 0) for m in modes]
    y_pos = np.arange(len(modes))
    bar_colors = ["#1d4ed8", "#7c3aed", "#b45309", "#dc2626", "#0f766e"]
    bars = ax.barh(y_pos, counts, color=bar_colors, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(modes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Flagged Sources (Borderline + Rejected)")
    ax.set_title("B. Flagged Sources by Primary Failure Mode", fontweight="bold", fontsize=10)
    for bar, val in zip(bars, counts):
        ax.text(val + max(1, max(counts) * 0.015), bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)
    ax.set_xlim(0, max(1, max(counts) * 1.15))
    ax.grid(axis="x", alpha=0.25)

    # Panel C: 3-Survey vs 6-Survey Comparison
    ax = axes[1, 0]
    cats = ["Clean (%)", "Borderline (%)", "Rejected (%)"]
    vals3 = [res3.summary["clean_pct"], res3.summary["borderline_pct"], res3.summary["rejected_pct"]]
    vals6 = [res6.summary["clean_pct"], res6.summary["borderline_pct"], res6.summary["rejected_pct"]]
    x = np.arange(len(cats))
    width = 0.34
    b3 = ax.bar(x - width / 2, vals3, width, label="3-Survey (Gaia+PS1+ZTF)", color="#94a3b8")
    b6 = ax.bar(x + width / 2, vals6, width, label="6-Survey (Full astrovet-6band)", color="#1d4ed8")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylabel("Percentage of Sources (%)")
    ax.set_ylim(0, 108)
    ax.set_title("C. 3-Survey Optical vs. 6-Survey Rejection Yield", fontweight="bold", fontsize=10)
    ax.legend(fontsize=8, frameon=True)
    for rect in list(b3) + list(b6):
        h_val = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h_val + 1.5, f"{h_val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Sky Distribution
    ax = axes[1, 1]
    for lbl, (col, title) in color_map.items():
        sub = df6[df6["vetting_label"] == lbl]
        ax.scatter(sub["ra"], sub["dec"], s=8, alpha=0.65, color=col, label=title, edgecolors="none")
    ax.invert_xaxis()
    ax.set_xlabel("RA (deg, ICRS)")
    ax.set_ylabel("Dec (deg, ICRS)")
    ax.set_title(f"D. Spatial Vetting Map (RA={ra}°, Dec={dec}°, r={radius_deg}°)", fontweight="bold", fontsize=10)
    ax.grid(alpha=0.25)

    fig.suptitle(
        f"astrovet-6band Benchmark — NGC 752 (N={res6.summary['total_sources']} Gaia DR3 Sources)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    chart_path = out_dir / "benchmark_charts.png"
    fig.savefig(chart_path, dpi=300)
    plt.close(fig)

    summary_payload = {
        "benchmark_6band": res6.summary,
        "benchmark_3band": res3.summary,
        "survey_status": res6.survey_status,
    }
    (out_dir / "ngc752_benchmark_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    return chart_path, summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate astrovet-6band paper figures and benchmark summary.")
    parser.add_argument("--ra", type=float, default=29.42)
    parser.add_argument("--dec", type=float, default=37.78)
    parser.add_argument("--radius", type=float, default=0.5)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_assets"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path, png_path = generate_architecture_diagram(args.out_dir)
    print(f"Generated architecture diagram: {pdf_path}, {png_path}")

    chart_path, summary = generate_benchmark_charts(
        args.out_dir, ra=args.ra, dec=args.dec, radius_deg=args.radius
    )
    print(f"Generated benchmark charts: {chart_path}")
    print(
        f"6-band summary: N={summary['benchmark_6band']['total_sources']}, "
        f"Clean={summary['benchmark_6band']['clean_pct']}%, "
        f"Rejected={summary['benchmark_6band']['rejected_pct']}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

