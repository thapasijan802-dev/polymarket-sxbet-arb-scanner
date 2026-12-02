"""Test isolation: no test may ever read or write the production data/ or logs/ files.

On EC2 the default ``Settings()`` paths point at the live bot's SQLite DB (kill switch, locks,
matched pairs) and ``data/matched_pairs.json``. Every test gets per-test temp defaults instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from config import Settings

_PATH_FIELDS = {
    "sqlite_db_path": "arb_scanner.db",
    "matched_pairs_json_path": "matched_pairs.json",
    "arbs_csv_path": "arbs.csv",
    "trades_csv_path": "trades.csv",
}


@pytest.fixture(autouse=True)
def _isolate_default_data_paths(tmp_path: Path):
    fields = Settings.model_fields
    saved = {name: fields[name].default for name in _PATH_FIELDS}
    iso = tmp_path / "_isolated_defaults"
    for name, fname in _PATH_FIELDS.items():
        fields[name].default = iso / fname
    Settings.model_rebuild(force=True)
    try:
        yield
    finally:
        for name, val in saved.items():
            fields[name].default = val
        Settings.model_rebuild(force=True)
