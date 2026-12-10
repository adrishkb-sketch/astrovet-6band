"""FastAPI backend serving the astrovet-6band local web workbench."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .cache import CatalogCache
from .config import ALL_SURVEYS, DEFAULT_CACHE_DIR, QueryConfig
from .pipeline import run_csv_vetting, run_field_vetting

app = FastAPI(
    title="astrovet-6band",
    version="0.1.0",
    description="Multi-survey photometric and astrometric outlier-vetting workbench.",
)


def _resolve_web_index() -> Path:
    """Locate web/index.html relative to package root or current working directory."""
    candidates = [
        Path(__file__).resolve().parents[2] / "web" / "index.html",
        Path.cwd() / "web" / "index.html",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not locate web/index.html")


class FieldVettingRequest(BaseModel):
    """Request payload for sky cone vetting."""

    ra: float = Field(..., ge=0.0, le=360.0)
    dec: float = Field(..., ge=-90.0, le=90.0)
    radius: float = Field(0.5, gt=0.0, le=2.5)
    surveys: list[str] = Field(default_factory=lambda: list(ALL_SURVEYS))
    use_cache: bool = True
    max_rows: int = Field(2500, ge=10, le=10000)


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    """Serve the single-page local web workbench."""
    return FileResponse(_resolve_web_index())


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Health check endpoint."""
    return {"status": "ok", "package": "astrovet-6band", "surveys": list(ALL_SURVEYS)}


@app.post("/api/vet/field")
def vet_field(payload: FieldVettingRequest) -> dict[str, Any]:
    """Run 6-survey vetting on a sky cone."""
    cfg = QueryConfig(
        cache_dir=DEFAULT_CACHE_DIR,
        use_cache=payload.use_cache,
        max_gaia_rows=payload.max_rows,
    )
    cache = CatalogCache(cfg.cache_dir) if payload.use_cache else None
    result = run_field_vetting(
        ra=payload.ra,
        dec=payload.dec,
        radius_deg=payload.radius,
        enabled_surveys=payload.surveys,
        config=cfg,
        cache=cache,
    )
    return result.to_json_dict()


@app.post("/api/vet/csv")
async def vet_csv(
    file: UploadFile = File(...),
    surveys: str = Form(",".join(ALL_SURVEYS)),
    use_cache: bool = Form(True),
) -> dict[str, Any]:
    """Run 6-survey vetting on an uploaded candidate CSV."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    try:
        cand_df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {exc}") from exc

    try:
        survey_list = json.loads(surveys) if surveys.strip().startswith("[") else [
            s.strip() for s in surveys.split(",") if s.strip()
        ]
    except Exception:
        survey_list = list(ALL_SURVEYS)

    cfg = QueryConfig(cache_dir=DEFAULT_CACHE_DIR, use_cache=use_cache)
    cache = CatalogCache(cfg.cache_dir) if use_cache else None

    try:
        result = run_csv_vetting(
            candidates_df=cand_df,
            enabled_surveys=survey_list,
            config=cfg,
            cache=cache,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return result.to_json_dict()


@app.post("/api/export/csv")
def export_csv(payload: dict[str, Any]) -> StreamingResponse:
    """Convert vetted source records back into a downloadable CSV stream."""
    sources = payload.get("sources", [])
    df = pd.DataFrame(sources)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=astrovet_vetted.csv"},
    )

