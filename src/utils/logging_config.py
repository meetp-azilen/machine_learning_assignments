"""Console and file logging, plus one structured JSON record per run."""
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, force=True, format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / "pipeline.log")])
    logging.getLogger("matplotlib").setLevel(logging.WARNING)


class RunRecord:
    """Context manager that appends a run's metadata to pipeline_runs.jsonl, even when the run fails."""

    def __init__(self, log_dir: Path, command: str):
        self.path = log_dir / "pipeline_runs.jsonl"
        self.data = {"run_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-") + uuid.uuid4().hex[:6],
                     "command": command, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "stage_seconds": {}, "warnings": [], "error": None}
        self.clock = time.perf_counter()

    def stage(self, name: str, function, *args):
        start = time.perf_counter()
        try:
            return function(*args)
        finally:
            self.data["stage_seconds"][name] = round(time.perf_counter() - start, 2)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, _):
        if exc:
            self.data["error"] = f"{exc_type.__name__}: {exc}"
        self.data |= {"status": "failed" if exc else "success",
                      "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "execution_seconds": round(time.perf_counter() - self.clock, 2)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as handle:
            handle.write(json.dumps(self.data, default=str) + "\n")
