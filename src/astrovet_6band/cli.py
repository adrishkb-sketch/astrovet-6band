"""Command-line interface for astrovet-6band."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from .cache import CatalogCache
from .config import ALL_SURVEYS, DEFAULT_CACHE_DIR, QueryConfig
from .pipeline import run_csv_vetting, run_field_vetting


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="astrovet",
        description="astrovet-6band: 6-survey photometric and astrometric outlier-vetting engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Field mode
    p_field = sub.add_parser("field", help="Vet all Gaia sources within a sky cone.")
    p_field.add_argument("--ra", type=float, required=True, help="Field center RA (deg, ICRS).")
    p_field.add_argument("--dec", type=float, required=True, help="Field center Dec (deg, ICRS).")
    p_field.add_argument("--radius", type=float, default=0.5, help="Cone radius (deg).")
    p_field.add_argument("--out", type=Path, required=True, help="Output vetted CSV path.")
    p_field.add_argument(
        "--surveys",
        type=str,
        default=",".join(ALL_SURVEYS),
        help="Comma-separated survey keys (gaia,ps1,ztf,twomass,allwise,sdss_galex).",
    )
    p_field.add_argument("--max-rows", type=int, default=5000, help="Max Gaia rows per cone.")
    p_field.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local cache directory.")
    p_field.add_argument("--no-cache", action="store_true", help="Bypass local cache.")
    p_field.add_argument("--summary-json", type=Path, default=None, help="Optional path for summary JSON.")

    # CSV mode
    p_csv = sub.add_parser("csv", help="Vet an uploaded candidate CSV table.")
    p_csv.add_argument("--input", type=Path, required=True, help="Input CSV with ra, dec columns.")
    p_csv.add_argument("--out", type=Path, required=True, help="Output vetted CSV path.")
    p_csv.add_argument(
        "--surveys",
        type=str,
        default=",".join(ALL_SURVEYS),
        help="Comma-separated survey keys (gaia,ps1,ztf,twomass,allwise,sdss_galex).",
    )
    p_csv.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local cache directory.")
    p_csv.add_argument("--no-cache", action="store_true", help="Bypass local cache.")
    p_csv.add_argument("--summary-json", type=Path, default=None, help="Optional path for summary JSON.")

    # Serve mode
    p_serve = sub.add_parser("serve", help="Launch the local FastAPI web workbench.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host.")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port.")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload.")

    return parser


def _print_summary(summary: dict, out_path: Path) -> None:
    print(
        f"[astrovet] Mode={summary['query_mode']} | Sources={summary['total_sources']} | "
        f"Clean={summary['clean_count']} ({summary['clean_pct']}%) | "
        f"Borderline={summary['borderline_count']} ({summary['borderline_pct']}%) | "
        f"Rejected={summary['rejected_count']} ({summary['rejected_pct']}%) | "
        f"MeanRel={summary['mean_reliability_score']:.3f} | "
        f"Elapsed={summary['elapsed_sec']:.2f}s -> {out_path}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``astrovet`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        import uvicorn

        uvicorn.run("astrovet_6band.app:app", host=args.host, port=args.port, reload=args.reload)
        return 0

    surveys = [s.strip() for s in args.surveys.split(",") if s.strip()]
    use_cache = not args.no_cache
    cfg = QueryConfig(
        cache_dir=args.cache_dir,
        use_cache=use_cache,
        max_gaia_rows=getattr(args, "max_rows", 5000),
    )
    cache = CatalogCache(args.cache_dir) if use_cache else None

    if args.command == "field":
        result = run_field_vetting(
            ra=args.ra,
            dec=args.dec,
            radius_deg=args.radius,
            enabled_surveys=surveys,
            config=cfg,
            cache=cache,
        )
    elif args.command == "csv":
        if not args.input.exists():
            print(f"Error: input CSV not found: {args.input}", file=sys.stderr)
            return 1
        cand_df = pd.read_csv(args.input)
        result = run_csv_vetting(
            candidates_df=cand_df,
            enabled_surveys=surveys,
            config=cfg,
            cache=cache,
        )
    else:
        parser.print_help()
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(args.out, index=False)
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(
            json.dumps({"summary": result.summary, "survey_status": result.survey_status}, indent=2),
            encoding="utf-8",
        )
    _print_summary(result.summary, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

