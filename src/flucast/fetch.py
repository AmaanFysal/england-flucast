"""Fetch UKHSA dashboard data and store each fetch unchanged as a dated snapshot.

The API only returns the latest (revised) values, so every fetch is kept as its own
snapshot. A snapshot is the record of what was known on that date.

Layout:
    data/raw/<snapshot_id>/manifest.json
    data/raw/<snapshot_id>/<geography>/<metric>/page-001.json.gz

Each page file is the exact response body, gzipped. The manifest records the URL and
the sha256 of the uncompressed bytes for every page.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

import httpx

from flucast.config import load_config, repo_path

SNAPSHOT_FORMAT = "%Y-%m-%dT%H%M%SZ"


@dataclass(frozen=True)
class Series:
    geography_type: str
    geography: str
    metric: str

    def url(self, cfg: dict) -> str:
        api = cfg["api"]
        return (
            f"{api['base_url']}/{api['topic_path']}"
            f"/geography_types/{quote(self.geography_type)}"
            f"/geographies/{quote(self.geography)}"
            f"/metrics/{self.metric}?page_size={api['page_size']}"
        )

    def directory(self) -> str:
        return f"{self.geography.replace(' ', '_')}/{self.metric}"


@dataclass(frozen=True)
class SnapshotResult:
    snapshot_id: str
    path: Path
    is_new: bool


def series_to_fetch(cfg: dict) -> list[Series]:
    metrics = cfg["snapshot"]["metrics"]
    out = [Series("Nation", "England", m) for m in metrics]
    out += [Series("UKHSA Region", r, m) for r in cfg["snapshot"]["regions"] for m in metrics]
    return out


def fetch_pages(client: httpx.Client, url: str, retries: int) -> list[tuple[str, bytes]]:
    """Follow the API's `next` links. Returns (url, raw body) for each page."""
    pages, rows, expected = [], 0, None
    first_url = url
    while url:
        body = _get(client, url, retries)
        parsed = json.loads(body)
        pages.append((url, body))
        rows += len(parsed["results"])
        expected = parsed["count"] if expected is None else expected
        url = parsed.get("next")
    if rows != expected:
        raise RuntimeError(f"{first_url}: received {rows} rows but the API reported {expected}")
    return pages


def _get(client: httpx.Client, url: str, retries: int) -> bytes:
    for attempt in range(retries + 1):
        try:
            response = client.get(url)
            response.raise_for_status()
            return response.content
        except httpx.HTTPError:
            if attempt == retries:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def content_hash(pages_by_series: dict[str, list[bytes]]) -> str:
    """Hash of the parsed records, independent of page order and JSON formatting."""
    digest = hashlib.sha256()
    for key in sorted(pages_by_series):
        rows = []
        for body in pages_by_series[key]:
            rows.extend(json.loads(body)["results"])
        rows.sort(key=lambda r: json.dumps(r, sort_keys=True))
        digest.update(key.encode())
        digest.update(json.dumps(rows, sort_keys=True).encode())
    return digest.hexdigest()


def list_snapshots(raw_dir: Path | None = None, cfg: dict | None = None) -> list[Path]:
    raw_dir = raw_dir or repo_path((cfg or load_config())["snapshot"]["raw_dir"])
    if not raw_dir.exists():
        return []
    return sorted(p for p in raw_dir.iterdir() if (p / "manifest.json").exists())


def take_snapshot(
    cfg: dict | None = None,
    raw_dir: Path | None = None,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> SnapshotResult:
    """Fetch every configured series. Keeps the snapshot only if the data changed."""
    cfg = cfg or load_config()
    raw_dir = raw_dir or repo_path(cfg["snapshot"]["raw_dir"])
    now = now or datetime.now(UTC)
    snapshot_id = now.strftime(SNAPSHOT_FORMAT)
    client = client or httpx.Client(
        timeout=cfg["api"]["timeout_seconds"],
        headers={"User-Agent": "flucast (open-source flu forecasting project)"},
    )

    tmp = raw_dir / f".tmp-{snapshot_id}"
    if tmp.exists():
        shutil.rmtree(tmp)
    files, bodies = [], {}
    for series in series_to_fetch(cfg):
        pages = fetch_pages(client, series.url(cfg), cfg["api"]["retries"])
        bodies[series.directory()] = [body for _, body in pages]
        for i, (url, body) in enumerate(pages, start=1):
            rel = f"{series.directory()}/page-{i:03d}.json.gz"
            dest = tmp / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(gzip.compress(body, mtime=0))
            files.append(
                {
                    "path": rel,
                    "geography_type": series.geography_type,
                    "geography": series.geography,
                    "metric": series.metric,
                    "url": url,
                    "sha256": hashlib.sha256(body).hexdigest(),
                    "bytes": len(body),
                }
            )

    manifest = {
        "snapshot_id": snapshot_id,
        "fetched_at": now.isoformat(),
        "content_sha256": content_hash(bodies),
        "files": files,
    }

    previous = list_snapshots(raw_dir)
    if previous:
        prev_manifest = json.loads((previous[-1] / "manifest.json").read_text())
        if prev_manifest["content_sha256"] == manifest["content_sha256"]:
            shutil.rmtree(tmp)
            return SnapshotResult(previous[-1].name, previous[-1], is_new=False)

    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    final = raw_dir / snapshot_id
    tmp.rename(final)
    return SnapshotResult(snapshot_id, final, is_new=True)
