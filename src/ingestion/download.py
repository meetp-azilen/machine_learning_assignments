"""Shared download logic: retry, validate, write atomically, and record a checksum."""
import hashlib
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import requests

log = logging.getLogger("ingestion")
RETRY_STATUS = {429, 500, 502, 503, 504}


class IngestError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class Manifest:
    """data/bronze/manifest.json: one entry per source file, with its checksum and row count."""

    def __init__(self, bronze: Path):
        self.bronze = bronze
        self.path = bronze / "manifest.json"
        self.entries = json.loads(self.path.read_text()) if self.path.exists() else {}

    def is_current(self, dest: Path) -> bool:
        entry = self.entries.get(str(dest.relative_to(self.bronze)))
        return bool(entry) and dest.exists() and sha256(dest) == entry["sha256"]

    def record(self, dest: Path, source: str, url: str, rows: int) -> None:
        self.entries[str(dest.relative_to(self.bronze))] = {
            "source": source, "url": url, "sha256": sha256(dest), "bytes": dest.stat().st_size, "rows": rows,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        temporary = self.path.with_suffix(".part")
        temporary.write_text(json.dumps(self.entries, indent=2, sort_keys=True))
        os.replace(temporary, self.path)


def _wait(response, attempt: int) -> float:
    header = response.headers.get("Retry-After", "") if response is not None else ""
    return min(int(header), 60) if header.isdigit() else 2 ** (attempt - 1)


def fetch(manifest: Manifest, source: str, url: str, dest: Path, validate: Callable[[Path], int], http: dict,
          params: dict | None = None) -> bool:
    """Download url to dest unless a valid copy exists. validate returns the row count or raises.

    Returns True if a file was downloaded and False if the existing one was reused.
    """
    if manifest.is_current(dest):
        log.info("skip %s: already ingested, checksum matches", dest.name)
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".part")
    try:
        for attempt in range(1, http["attempts"] + 1):
            response = None
            try:
                with requests.get(url, params=params, timeout=http["timeout_seconds"], stream=True) as response:
                    if response.status_code >= 400 and response.status_code not in RETRY_STATUS:
                        raise IngestError(f"{source}: HTTP {response.status_code} for {response.url}. "
                                          "Check that this period has been published.")
                    response.raise_for_status()
                    with temporary.open("wb") as handle:
                        for chunk in response.iter_content(1 << 20):
                            handle.write(chunk)
                rows = validate(temporary)
                break
            except IngestError:
                raise
            except Exception as error:  # network failure, retryable status, or an invalid file
                if attempt == http["attempts"]:
                    raise IngestError(f"{source}: failed after {attempt} attempts: {error}") from error
                delay = _wait(response, attempt)
                log.warning("%s attempt %d failed (%s); retrying in %ss", source, attempt, error, delay)
                time.sleep(delay)
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)
    manifest.record(dest, source, url, rows)
    log.info("downloaded %s: %s rows", dest.name, f"{rows:,}")
    return True
