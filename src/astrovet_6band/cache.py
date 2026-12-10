"""Local SQLite + Parquet caching for catalog query results."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DEFAULT_CACHE_DIR


class CatalogCache:
    """Thread-safe SQLite-indexed Parquet cache for astronomical catalog tables."""

    def __init__(self, cache_dir: Path | str = DEFAULT_CACHE_DIR) -> None:
        self.cache_dir = Path(cache_dir)
        self.tables_dir = self.cache_dir / "tables"
        self.db_path = self.cache_dir / "astrovet_cache.sqlite"
        self._lock = threading.Lock()
        self._init_storage()

    def _init_storage(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS catalog_cache (
                    cache_key TEXT PRIMARY KEY,
                    survey TEXT NOT NULL,
                    query_params TEXT NOT NULL,
                    parquet_path TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_key(survey: str, params: dict[str, Any]) -> str:
        """Compute a deterministic SHA-256 cache key for a survey query."""
        payload = json.dumps({"survey": survey, "params": params}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]

    def get(
        self,
        survey: str,
        params: dict[str, Any],
        max_age_sec: float | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]] | None:
        """Return cached DataFrame and metadata if present and valid."""
        key = self.make_key(survey, params)
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                row = conn.execute(
                    "SELECT parquet_path, created_at, metadata_json FROM catalog_cache WHERE cache_key = ?",
                    (key,),
                ).fetchone()
        if row is None:
            return None

        parquet_path_str, created_at, metadata_json = row
        if max_age_sec is not None and (time.time() - float(created_at)) > max_age_sec:
            return None

        parquet_path = Path(parquet_path_str)
        if not parquet_path.exists():
            return None

        try:
            df = pd.read_parquet(parquet_path)
            meta = json.loads(metadata_json)
            meta["cache_hit"] = True
            return df, meta
        except Exception:
            return None

    def put(
        self,
        survey: str,
        params: dict[str, Any],
        df: pd.DataFrame,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        """Persist a DataFrame as Parquet and record its entry in SQLite."""
        key = self.make_key(survey, params)
        parquet_path = self.tables_dir / f"{survey}_{key}.parquet"
        meta = dict(metadata or {})
        meta.pop("cache_hit", None)

        clean_df = df.copy()
        for col in clean_df.columns:
            if clean_df[col].dtype == object:
                clean_df[col] = clean_df[col].astype(str).replace({"None": "", "nan": "", "<NA>": ""})

        with self._lock:
            clean_df.to_parquet(parquet_path, index=False)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO catalog_cache
                    (cache_key, survey, query_params, parquet_path, row_count, created_at, metadata_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        key,
                        survey,
                        json.dumps(params, sort_keys=True, default=str),
                        str(parquet_path),
                        int(len(clean_df)),
                        float(time.time()),
                        json.dumps(meta, default=str),
                    ),
                )
                conn.commit()
        return parquet_path

    def clear(self) -> int:
        """Remove all cached entries and return count of removed rows."""
        with self._lock:
            with sqlite3.connect(self.db_path) as conn:
                cur = conn.execute("SELECT COUNT(*) FROM catalog_cache")
                count = int(cur.fetchone()[0])
                conn.execute("DELETE FROM catalog_cache")
                conn.commit()
            for p in self.tables_dir.glob("*.parquet"):
                p.unlink(missing_ok=True)
        return count

