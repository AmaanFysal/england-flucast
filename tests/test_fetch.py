import gzip
import json
from datetime import UTC, datetime

import httpx
import pytest

from flucast.fetch import list_snapshots, take_snapshot


def _record(geo, metric, week, value):
    return {
        "theme": "infectious_disease",
        "sub_theme": "respiratory",
        "topic": "Influenza",
        "geography_type": "Nation" if geo == "England" else "UKHSA Region",
        "geography": geo,
        "metric": metric,
        "stratum": "default",
        "sex": "all",
        "age": "all",
        "date": week,
        "metric_value": value,
        "in_reporting_delay_period": False,
    }


def make_client(value=1.0, report_count=None):
    """Fake API: two pages per series."""

    def handler(request: httpx.Request) -> httpx.Response:
        parts = request.url.path.split("/")
        geo, metric = parts[-3], parts[-1]
        page = int(request.url.params.get("page", 1))
        rec = _record(geo, metric, "2026-11-16" if page == 1 else "2026-11-23", value)
        nxt = str(request.url.copy_merge_params({"page": 2})) if page == 1 else None
        body = {"count": report_count or 2, "next": nxt, "previous": None, "results": [rec]}
        return httpx.Response(200, content=json.dumps(body).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_snapshot_saves_raw_pages_unchanged(cfg, tmp_path):
    r = take_snapshot(cfg, tmp_path, make_client(), datetime(2026, 12, 3, 15, tzinfo=UTC))
    assert r.is_new and r.snapshot_id == "2026-12-03T150000Z"
    manifest = json.loads((r.path / "manifest.json").read_text())
    n_series = len(cfg["snapshot"]["metrics"]) * (1 + len(cfg["snapshot"]["regions"]))
    assert len(manifest["files"]) == 2 * n_series
    f = manifest["files"][0]
    body = gzip.decompress((r.path / f["path"]).read_bytes())
    assert json.loads(body)["results"][0]["geography"] == "England"
    import hashlib

    assert hashlib.sha256(body).hexdigest() == f["sha256"]


def test_unchanged_data_does_not_create_a_snapshot(cfg, tmp_path):
    take_snapshot(cfg, tmp_path, make_client(), datetime(2026, 12, 3, 15, tzinfo=UTC))
    r = take_snapshot(cfg, tmp_path, make_client(), datetime(2026, 12, 3, 16, tzinfo=UTC))
    assert not r.is_new
    assert len(list_snapshots(tmp_path)) == 1
    r = take_snapshot(cfg, tmp_path, make_client(value=2.0), datetime(2026, 12, 3, 17, tzinfo=UTC))
    assert r.is_new
    assert len(list_snapshots(tmp_path)) == 2


def test_row_count_mismatch_fails(cfg, tmp_path):
    with pytest.raises(RuntimeError, match="API reported 5"):
        take_snapshot(cfg, tmp_path, make_client(report_count=5), datetime(2026, 12, 3, tzinfo=UTC))
