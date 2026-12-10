"""Local browser dashboard for running and inspecting MorphoVoxel experiments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import mimetypes
import os
import re
import secrets
import signal
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import torch

from .config import load_config, resolve_hidden_layers, save_config
from .environment import ENVIRONMENT_CHANNELS, ENVIRONMENT_PARAMETERS, ENVIRONMENT_SCHEMA_VERSION, EnvironmentSpec
from .genomes import TREE_FAMILIES, TREE_GENE_SPECS, TREE_GENOME_VERSION, TreeGenome
from .lab import LabSession, find_checkpoint, list_checkpoints
from .random_utils import resolve_device
from .targets.targets_3d import TREE_TARGET_COMPATIBLE_VERSIONS, TREE_TARGET_VERSION
from .variant_archive import VariantArchive

CONFIGS: dict[str, tuple[str, str, str, str]] = {
    "full_experiment.yaml": ("experiments", "Full tree workbench", "Specialist through environment training, in order", "scripts/run_full_experiment.py"),
    "tree_specialist.yaml": ("specialist", "Tree specialist", "Reliable single-tree baseline", "morphovoxel.train"),
    "tree_family.yaml": ("family", "Tree genome family", "Continuous inherited tree controls", "morphovoxel.train"),
    "tree_regeneration.yaml": ("regeneration", "Tree regeneration", "Persistent family with damage training", "morphovoxel.train"),
    "tree_environment.yaml": ("environment", "Environment-conditioned trees", "Light, water, obstacles, and wind", "morphovoxel.train"),
    "tree_family_finetune.yaml": ("family", "Tree variation fine-tune", "Continue a trained checkpoint at lower learning rate", "morphovoxel.train"),
    "smoke_tree_specialist.yaml": ("specialist", "Tree specialist smoke", "Fast pipeline check", "morphovoxel.train"),
    "smoke_tree_family.yaml": ("family", "Tree family smoke", "Fast continuous-genome check", "morphovoxel.train"),
    "smoke_tree_regeneration.yaml": ("regeneration", "Tree regeneration smoke", "Fast damage-pipeline check", "morphovoxel.train"),
    "smoke_tree_environment.yaml": ("environment", "Tree environment smoke", "Fast context-pipeline check", "morphovoxel.train"),
}

MEDIA_SUFFIXES = {".gif", ".png", ".jpg", ".jpeg", ".webp"}
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _inside(root: Path, relative: str) -> Path:
    """Resolve a relative path without allowing traversal outside root."""
    if Path(relative).is_absolute():
        raise ValueError("absolute paths are not allowed")
    root = root.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise ValueError("path leaves the allowed directory")
    return target


def _csv_preview(path: Path, limit: int = 20) -> dict[str, Any]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)[-limit:]
        return {"name": path.name, "columns": reader.fieldnames or [], "rows": rows}


def _run_kind(run: Path) -> str:
    config_path = run / "config.yaml"
    if not config_path.exists():
        return "experiments"
    try:
        config = load_config(config_path)
    except (OSError, ValueError):
        return "experiments"
    model_kind = str(config.get("model_kind", ""))
    if model_kind == "tree_specialist":
        return "specialist"
    if model_kind in {"tree_family", "tree_gene"}:
        if config.get("damage_probability"):
            return "regeneration"
        if config.get("validation_environment_specs") or "environment" in run.name.lower():
            return "environment"
        return "family"
    return "experiments"


def build_state(project_root: Path) -> dict[str, Any]:
    """Return dashboard data derived only from configs and run artifacts."""
    configs = []
    for filename, (kind, title, subtitle, _) in CONFIGS.items():
        path = project_root / "configs" / filename
        if path.exists():
            configs.append({
                "name": filename, "kind": kind, "title": title, "subtitle": subtitle,
                "content": path.read_text(encoding="utf-8"),
            })

    runs = []
    runs_root = project_root / "runs"
    for run in runs_root.iterdir() if runs_root.exists() else ():
        if not run.is_dir() or run.name.startswith("."):
            continue
        try:
            run_config = load_config(run / "config.yaml") if (run / "config.yaml").is_file() else {}
        except (OSError, ValueError):
            run_config = {}
        try:
            run_metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            run_metadata = {}
        model_kind = str(run_metadata.get("model_kind") or run_config.get("model_kind") or "")
        context_channels = int(run_metadata.get(
            "context_channels",
            run_config.get("context_channels", len(ENVIRONMENT_CHANNELS) if run_config.get("environment_conditioning") else 0),
        ))
        target_config = run_config.get("target_generator", {})
        target_config_version = target_config.get("version") if isinstance(target_config, dict) else None
        tree_schema_compatible = model_kind not in {"tree_specialist", "tree_family", "tree_gene"} or (
            run_metadata.get("genome_schema_version", run_config.get("genome_schema_version")) == TREE_GENOME_VERSION
            and run_metadata.get("target_generator_version", target_config_version) in TREE_TARGET_COMPATIBLE_VERSIONS
        )
        media = [
            {
                "name": path.name,
                "url": "/media/" + quote(path.relative_to(runs_root).as_posix(), safe="/") + f"?v={path.stat().st_mtime_ns}",
            }
            for path in sorted((run / "visualizations").glob("*"))
            if not path.name.startswith(".") and path.suffix.lower() in MEDIA_SUFFIXES
        ] if (run / "visualizations").exists() else []
        metrics = []
        if (run / "metrics").exists():
            for path in sorted((run / "metrics").glob("*.csv")):
                try:
                    metrics.append(_csv_preview(path))
                except (OSError, UnicodeError, csv.Error):
                    continue
        logs = ""
        if (run / "logs.csv").exists():
            logs = "\n".join((run / "logs.csv").read_text(encoding="utf-8").splitlines()[-12:])
        timestamps = [run.stat().st_mtime]
        for path in run.rglob("*"):
            if any(part.startswith(".") for part in path.relative_to(run).parts):
                continue
            try:
                if path.is_file():
                    timestamps.append(path.stat().st_mtime)
            except FileNotFoundError:
                continue
        updated = max(timestamps)
        runs.append({
            "name": run.name, "kind": _run_kind(run), "media": media, "metrics": metrics,
            "logs": logs, "updated": datetime.fromtimestamp(updated, timezone.utc).isoformat(),
            "lab_ready": (run / "config.yaml").is_file() and find_checkpoint(run) is not None,
            "checkpoints": [path.name for path in list_checkpoints(run)],
            "model_kind": model_kind, "context_channels": context_channels,
            "tree_schema_compatible": tree_schema_compatible,
            "preset": run_config.get("dashboard_preset") or None,
            "settings": {
                key: run_config[key]
                for key in (
                    "model_kind", "world_size", "batch_size", "iterations",
                    "rollout_steps", "persistence_steps", "learning_rate", "device",
                    "gradient_accumulation", "gradient_accumulation_steps",
                    "family_curriculum", "model_width", "hidden_layers", "tree_genome",
                )
                if key in run_config
            },
        })
    runs.sort(key=lambda item: item["updated"], reverse=True)
    cuda_available = torch.cuda.is_available()
    return {
        "configs": configs, "runs": runs,
        "hardware": {
            "auto_device": str(resolve_device("auto")), "cuda_available": cuda_available,
            "mps_available": torch.backends.mps.is_available(),
            "cuda_name": torch.cuda.get_device_name(0) if cuda_available else None,
            "torch_version": torch.__version__,
        },
    }


def _variant_view(record: Any) -> dict[str, Any]:
    """Return archive metadata with browser-safe preview routes."""
    value = record.to_dict()
    identifier = quote(record.variant_id, safe="")
    value["preview_urls"] = {
        name.removesuffix("_preview"): f"/api/archive/{identifier}/preview/{name.removesuffix('_preview')}"
        for name in record.artifacts if name.endswith("_preview")
    }
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _process_snapshot(pid: int | None = None) -> dict[int, tuple[str, str]]:
    """Read process identity and command on macOS/Linux, excluding zombies."""
    command = ["ps", "-ww", "-p", str(pid)] if pid is not None else ["ps", "-ww", "-ax"]
    result = subprocess.run(
        [*command, "-o", "pid=,lstart=,stat=,args="], capture_output=True, text=True, check=False,
        env={**os.environ, "LC_ALL": "C"},
    )
    if result.returncode not in (0, 1):
        raise OSError(f"Cannot inspect training processes: {result.stderr.strip()}")
    processes = {}
    for line in result.stdout.splitlines():
        fields = line.split(None, 7)
        if len(fields) == 8 and "Z" not in fields[6]:
            processes[int(fields[0])] = (" ".join(fields[1:6]), fields[7])
    return processes


class _RecoveredProcess:
    """A detached job cannot be wait()ed on; verify its identity before signaling."""

    def __init__(self, pid: int, identity: tuple[str, str]):
        self.pid = pid
        self.identity = identity
        self.returncode = None

    def poll(self) -> int | None:
        if self.returncode is None and _process_snapshot(self.pid).get(self.pid) != self.identity:
            # The OS does not expose a non-child's exit code. Never assume success.
            self.returncode = -1
        return self.returncode


def _recover_jobs(server: "DashboardServer") -> None:
    """Reconnect surviving dashboard jobs from their saved configs on macOS/Linux."""
    if os.name == "nt":
        return
    job_root = server.project_root / "runs" / ".ui_jobs"
    configs = list(job_root.glob("*.yaml"))
    if not configs:
        return
    processes = _process_snapshot()
    for config_path in configs:
        suffix = " --config " + str(config_path)
        matches = [(pid, identity) for pid, identity in processes.items() if identity[1].endswith(suffix)]
        if not matches:
            continue
        try:
            config = load_config(config_path)
        except (OSError, ValueError):
            continue
        filename = config.get("dashboard_preset")
        if filename not in CONFIGS:
            continue
        run_name = str(config.get("dashboard_run_name") or config.get("run_name") or f"ui_{Path(filename).stem}_{config_path.stem[-13:]}")
        if not RUN_NAME.fullmatch(run_name):
            continue
        kind, _, _, target = CONFIGS[filename]
        target_suffix = (" -m " if target.startswith("morphovoxel.") else " ") + target + suffix
        for pid, identity in matches:
            if not identity[1].endswith(target_suffix):
                continue
            try:
                # UI launches have their own session. Do not adopt pipeline children.
                if os.getpgid(pid) != pid:
                    continue
            except ProcessLookupError:
                continue
            job_id = config_path.stem
            runs_root = server.project_root / "runs"
            process_status = subprocess.run(
                ["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True, check=False,
            ).stdout.strip()
            server.jobs[job_id] = {
                "id": job_id, "process": _RecoveredProcess(pid, identity),
                "paused": process_status.startswith("T"),
                "config": filename, "run_name": run_name, "command": identity[1],
                "started": datetime.strptime(identity[0], "%a %b %d %H:%M:%S %Y").astimezone().isoformat(),
                "log_path": config_path.with_suffix(".log"), "config_path": config_path,
                "runs_root": runs_root,
                "live_path": None if kind == "experiments" else runs_root / run_name / "visualizations" / "live.png",
            }


def _training_progress(job: dict[str, Any], log: str, *, running: bool) -> dict[str, Any] | None:
    """Read completed optimizer iterations, independently of image previews."""
    losses, iteration = [], 0
    for match in re.finditer(r"^INFO step=(\d+) loss=(\S+)[^\n]*\n", log, re.MULTILINE):
        try:
            loss = float(match[2])
        except ValueError:
            continue
        if math.isfinite(loss):
            losses.append(loss)
            iteration = int(match[1])
    if not losses:
        return None
    samples = job.setdefault("_rate_samples", deque())
    if samples and len(losses) < samples[-1][1]:
        samples.clear()
        job.pop("_iterations_per_second", None)
    if running:
        now = time.monotonic()
        # Bound observations even with several browser tabs polling the server.
        if not samples or now - samples[-1][0] >= 1:
            samples.append((now, len(losses)))
        while len(samples) > 2 and samples[1][0] <= now - 30:
            samples.popleft()
        elapsed = now - samples[0][0]
        if elapsed >= 1:
            job["_iterations_per_second"] = (len(losses) - samples[0][1]) / elapsed
    recent_losses = losses[-200:]
    return {
        "iteration": iteration,
        "completed_iterations": len(losses),
        "iterations_per_second": job.get("_iterations_per_second"),
        "average_loss": math.fsum(recent_losses) / len(recent_losses),
    }


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    process = job["process"]
    return_code = process.poll()
    status = "running" if return_code is None else "complete" if return_code == 0 else "failed"
    if return_code is None and job.get("paused"):
        status = "paused"
    if job.get("stop_requested") and return_code is not None:
        status = "stopped"
    elif isinstance(process, _RecoveredProcess) and return_code is not None:
        status = "ended"
    try:
        log = job["log_path"].read_text(encoding="utf-8", errors="replace")
    except OSError:
        log = ""
    live = None
    live_path = job.get("live_path")
    if live_path and live_path.is_file():
        try:
            progress = json.loads(live_path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            progress = {}
        relative = live_path.relative_to(job["runs_root"]).as_posix()
        live = {
            **progress,
            "url": "/media/" + quote(relative, safe="/") + f"?v={live_path.stat().st_mtime_ns}",
        }
    progress = _training_progress(job, log, running=status == "running")
    if status == "paused" and progress:
        progress["iterations_per_second"] = 0.0
    return {
        "id": job["id"], "config": job["config"], "run_name": job["run_name"],
        "command": job["command"], "started": job["started"], "status": status,
        "return_code": None if isinstance(process, _RecoveredProcess) else return_code,
        "log": "\n".join(log.splitlines()[-80:]), "live": live,
        "progress": progress,
    }


def _pause_windows_job(job: dict[str, Any], paused: bool) -> None:
    # Windows has no SIGSTOP/SIGCONT. psutil suspends/resumes all threads and
    # checks process identity, including the children of experiment pipelines.
    import psutil

    changed = []
    try:
        if paused:
            parent = psutil.Process(job["process"].pid)
            parent.suspend()  # Prevent the pipeline launching another child.
            changed.append(parent)
            for child in parent.children(recursive=True):
                try:
                    child.suspend()
                    changed.append(child)
                except psutil.NoSuchProcess:
                    pass
        else:
            for process in reversed(job.get("_suspended_processes", [])):
                try:
                    process.resume()
                    changed.append(process)
                except psutil.NoSuchProcess:
                    pass
    except psutil.Error as error:
        # A failed request must not leave only part of the job suspended.
        for process in reversed(changed):
            try:
                process.resume() if paused else process.suspend()
            except psutil.Error:
                pass
        raise ValueError(f"Could not {'pause' if paused else 'resume'} job: {error}") from error
    job["_suspended_processes"] = changed if paused else []


def _set_job_paused(job: dict[str, Any], paused: bool) -> None:
    if job["process"].poll() is not None or job.get("stop_requested"):
        raise ValueError("only an active job can be paused or resumed")
    if bool(job.get("paused")) == paused:
        return
    if os.name == "nt":
        _pause_windows_job(job, paused)
    else:
        os.killpg(job["process"].pid, signal.SIGSTOP if paused else signal.SIGCONT)
    job["paused"] = paused
    # Starting a fresh window avoids counting paused time as slow training.
    job.pop("_rate_samples", None)
    job.pop("_iterations_per_second", None)


def _launch(server: "DashboardServer", payload: dict[str, Any]) -> dict[str, Any]:
    filename = str(payload.get("config", ""))
    if filename not in CONFIGS:
        raise ValueError("unknown configuration")
    content = payload.get("content")
    if not isinstance(content, str) or len(content.encode("utf-8")) > 1_000_000:
        raise ValueError("configuration content must be text under 1 MB")
    import yaml
    config = yaml.safe_load(content) or {}
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    device = str(payload.get("device", "auto")).lower()
    if device not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError("device must be auto, cpu, cuda, or mps")
    resolve_device(device)
    live_preview = payload.get("live_preview", True)
    if not isinstance(live_preview, bool):
        raise ValueError("live_preview must be true or false")
    overrides = {"device": device, "live_preview": live_preview}
    if filename == "full_experiment.yaml":
        model_config = config.setdefault("overrides", {})
        if not isinstance(model_config, dict):
            raise ValueError("full experiment overrides must be a mapping")
    else:
        model_config = config
    resolve_hidden_layers(model_config.get("model_width", 32), model_config.get("hidden_layers"))
    model_config.update(overrides)
    config["dashboard_preset"] = filename

    if filename != "full_experiment.yaml":
        required = [
            config.get("checkpoint"),
            config.get("resume"),
            config.get("initialize_from_specialist"),
            config.get("initialize_from_checkpoint"),
        ]
        missing = []
        for value in filter(None, required):
            path = Path(str(value))
            candidate = path if path.is_absolute() else server.project_root / path
            if not candidate.is_file():
                missing.append(str(path))
        if missing:
            raise ValueError(
                f"Missing prerequisite checkpoint(s): {', '.join(missing)}. "
                "Run the required training presets first, or launch Full experiment to build every phase in order."
            )

    with server.jobs_lock:
        if sum(job["process"].poll() is None for job in server.jobs.values()) >= 2:
            raise ValueError("two jobs are already running")
        job_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secrets.token_hex(2)
        requested_name = str(payload.get("run_name", "")).strip()
        configured_name = "" if filename.startswith("smoke_") else str(config.get("run_name", "")).strip()
        run_name = requested_name or configured_name or f"ui_{Path(filename).stem}_{job_id[-13:]}"
        if not RUN_NAME.fullmatch(run_name):
            raise ValueError("run name may contain only letters, numbers, underscores, and hyphens")
        if any(job["run_name"] == run_name and job["process"].poll() is None for job in server.jobs.values()):
            raise ValueError("that run name is already active")

        kind, _, _, target = CONFIGS[filename]
        run_path = server.project_root / "runs" / run_name
        if kind != "experiments" and run_path.exists():
            raise ValueError("that run name already exists; choose a new one")
        if kind != "experiments":
            config["run_name"] = run_name
            config["runs_root"] = "runs"
        job_root = server.project_root / "runs" / ".ui_jobs"
        job_root.mkdir(parents=True, exist_ok=True)
        config_path, log_path = job_root / f"{job_id}.yaml", job_root / f"{job_id}.log"
        config["dashboard_run_name"] = run_name
        save_config(config, config_path)
        command = [sys.executable]
        command += ["-m", target] if target.startswith("morphovoxel.") else [target]
        command += ["--config", str(config_path)]
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command, cwd=server.project_root, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt",
            )
        runs_root = server.project_root / "runs"
        server.jobs[job_id] = {
            "id": job_id, "process": process, "config": filename, "run_name": run_name,
            "command": " ".join(command), "started": datetime.now(timezone.utc).isoformat(), "log_path": log_path,
            "config_path": config_path,
            "runs_root": runs_root,
            "live_path": None if kind == "experiments" else runs_root / run_name / "visualizations" / "live.png",
        }
        return _job_view(server.jobs[job_id])


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], project_root: Path):
        super().__init__(address, DashboardHandler)
        self.project_root = project_root.resolve()
        self.token = secrets.token_urlsafe(24)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.jobs_lock = threading.Lock()
        _recover_jobs(self)
        # ponytail: one local lab session; add per-user sessions only if this server becomes multi-user.
        self.lab: LabSession | None = None
        self.lab_lock = threading.Lock()
        self.lab_load_lock = threading.Lock()
        self.validation_lock = threading.Lock()
        self.variant_archive = VariantArchive(self.project_root / "variant_archive")
        self.archive_lock = threading.Lock()


class InvalidRequestToken(PermissionError):
    pass


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def _send(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # Browser polling commonly cancels a stale response during refresh.
            return

    def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(json.dumps(value, allow_nan=False).encode(), "application/json; charset=utf-8", status)

    def _payload(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1_000_000:
            raise ValueError("request is too large")
        value = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(value, dict):
            raise ValueError("request body must be an object")
        if value.get("token") != self.server.token:
            raise InvalidRequestToken("invalid request token")
        return value

    def do_GET(self) -> None:  # noqa: N802
        route = urlparse(self.path)
        try:
            if route.path == "/":
                self._send(HTML.replace("__TOKEN__", self.server.token).encode(), "text/html; charset=utf-8")
            elif route.path == "/api/state":
                state = build_state(self.server.project_root)
                with self.server.jobs_lock:
                    state["jobs"] = [_job_view(job) for job in reversed(self.server.jobs.values())]
                with self.server.lab_lock:
                    state["lab"] = self.server.lab.summary() if self.server.lab else None
                self._json(state)
            elif route.path == "/api/lab/frame":
                query = parse_qs(route.query)
                view = query.get("view", ["slice"])[0]
                layer = int(query.get("layer", ["0"])[0])
                source = query.get("source", ["organism"])[0]
                with self.server.lab_lock:
                    if self.server.lab is None:
                        raise ValueError("open a checkpoint-backed run in the lab first")
                    self._send(self.server.lab.frame_png(view, layer, source), "image/png")
            elif route.path == "/api/lab/voxels":
                source = parse_qs(route.query).get("source", ["organism"])[0]
                with self.server.lab_lock:
                    if self.server.lab is None:
                        raise ValueError("open a checkpoint-backed run in the lab first")
                    self._json(self.server.lab.voxel_data(source=source))
            elif route.path == "/api/tree/schema":
                self._json({
                    "genome_schema_version": TREE_GENOME_VERSION,
                    "families": list(TREE_FAMILIES),
                    "genes": [spec.__dict__ for spec in TREE_GENE_SPECS],
                    "default_genome": TreeGenome().to_dict(),
                    "target_generator_version": TREE_TARGET_VERSION,
                    "environment_schema_version": ENVIRONMENT_SCHEMA_VERSION,
                    "environment_parameters": list(ENVIRONMENT_PARAMETERS),
                    "environment_channels": list(ENVIRONMENT_CHANNELS),
                    "default_environment": EnvironmentSpec().to_dict(),
                })
            elif route.path == "/api/archive":
                query = parse_qs(route.query)
                optional = lambda name: query.get(name, [None])[0] or None
                raw_score = optional("min_score")
                min_score = float(raw_score) if raw_score is not None else None
                if min_score is not None and (not math.isfinite(min_score) or not 0 <= min_score <= 1):
                    raise ValueError("min_score must be finite and within [0, 1]")
                with self.server.archive_lock:
                    records = self.server.variant_archive.list(
                        family=optional("family"), method=optional("method"),
                        model_kind=optional("model_kind"), min_score=min_score,
                    )
                self._json({"variants": [_variant_view(record) for record in records]})
            elif route.path.startswith("/api/archive/"):
                parts = route.path.removeprefix("/api/archive/").split("/")
                with self.server.archive_lock:
                    record = self.server.variant_archive.load(unquote(parts[0]))
                if len(parts) == 1:
                    self._json(_variant_view(record))
                elif len(parts) == 3 and parts[1] == "preview" and parts[2] in {"target", "final"}:
                    artifact = record.artifacts[f"{parts[2]}_preview"]
                    preview = record.directory / artifact["path"]
                    self._send(preview.read_bytes(), "image/png")
                else:
                    raise FileNotFoundError
            elif route.path.startswith("/media/"):
                relative = unquote(route.path.removeprefix("/media/"))
                path = _inside(self.server.project_root / "runs", relative)
                if not path.is_file() or path.suffix.lower() not in MEDIA_SUFFIXES:
                    raise FileNotFoundError
                self._send(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            else:
                raise FileNotFoundError
        except FileNotFoundError:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (OSError, ValueError) as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._payload()
            if self.path == "/api/run":
                self._json(_launch(self.server, payload), HTTPStatus.ACCEPTED)
            elif self.path == "/api/run/delete":
                run_name = str(payload.get("run", ""))
                if not RUN_NAME.fullmatch(run_name):
                    raise ValueError("unknown run")
                run = _inside(self.server.project_root / "runs", run_name)
                if not run.is_dir():
                    raise ValueError("unknown run")
                with self.server.jobs_lock:
                    if any(
                        job["run_name"] == run_name and job["process"].poll() is None
                        for job in self.server.jobs.values()
                    ):
                        raise ValueError("stop the active job before deleting its run")
                with self.server.lab_load_lock:
                    with self.server.lab_lock:
                        closed_lab = bool(self.server.lab and self.server.lab.run_name == run_name)
                        if closed_lab:
                            self.server.lab = None
                        shutil.rmtree(run)
                self._json({"deleted": run_name, "closed_lab": closed_lab})
            elif self.path == "/api/job/delete":
                job_id = str(payload.get("job", ""))
                with self.server.jobs_lock:
                    job = self.server.jobs.get(job_id)
                    if job is None:
                        raise ValueError("unknown job")
                    if job["process"].poll() is None:
                        raise ValueError("stop the active job before deleting it")
                    self.server.jobs.pop(job_id)
                for path in (job["log_path"], job.get("config_path")):
                    if isinstance(path, Path):
                        path.unlink(missing_ok=True)
                self._json({"deleted": job_id})
            elif self.path == "/api/checkpoint/delete":
                run_name = str(payload.get("run", ""))
                if not RUN_NAME.fullmatch(run_name):
                    raise ValueError("unknown run")
                checkpoint = payload.get("checkpoint")
                if not isinstance(checkpoint, str):
                    raise ValueError("checkpoint must be a filename")
                run = _inside(self.server.project_root / "runs", run_name)
                path = find_checkpoint(run, checkpoint)
                if path is None:
                    raise ValueError("unknown checkpoint")
                with self.server.jobs_lock:
                    if any(
                        job["run_name"] == run_name and job["process"].poll() is None
                        for job in self.server.jobs.values()
                    ):
                        raise ValueError("cannot delete a checkpoint while its run is active")
                with self.server.lab_load_lock:
                    with self.server.lab_lock:
                        closed_lab = bool(
                            self.server.lab
                            and self.server.lab.run_name == run_name
                            and self.server.lab.checkpoint_name == checkpoint
                        )
                        path.unlink()
                        if closed_lab:
                            self.server.lab = None
                self._json({"deleted": checkpoint, "run": run_name, "closed_lab": closed_lab})
            elif self.path == "/api/lab/load":
                run_name = str(payload.get("run", ""))
                if not RUN_NAME.fullmatch(run_name):
                    raise ValueError("unknown run")
                device = str(payload.get("device", "auto")).lower()
                if device not in {"auto", "cpu", "cuda", "mps"}:
                    raise ValueError("device must be auto, cpu, cuda, or mps")
                run = _inside(self.server.project_root / "runs", run_name)
                if not run.is_dir():
                    raise ValueError("unknown run")
                checkpoint = payload.get("checkpoint")
                if checkpoint is not None and not isinstance(checkpoint, str):
                    raise ValueError("checkpoint must be a filename")
                with self.server.lab_load_lock:
                    session = LabSession.from_run(run, device, checkpoint)
                with self.server.lab_lock:
                    self.server.lab = session
                    self._json(session.summary())
            elif self.path == "/api/evaluate":
                run_name = str(payload.get("run", ""))
                if not RUN_NAME.fullmatch(run_name):
                    raise ValueError("unknown run")
                run = _inside(self.server.project_root / "runs", run_name)
                if not run.is_dir():
                    raise ValueError("unknown run")
                checkpoint = payload.get("checkpoint")
                if not isinstance(checkpoint, str):
                    raise ValueError("checkpoint must be a filename")
                device = str(payload.get("device", "auto")).lower()
                if device not in {"auto", "cpu", "cuda", "mps"}:
                    raise ValueError("device must be auto, cpu, cuda, or mps")
                scope = str(payload.get("scope", "specimen"))
                if scope not in {"specimen", "family"}:
                    raise ValueError("scope must be specimen or family")
                horizons = payload.get("horizons", [1024, 2048])
                if (
                    not isinstance(horizons, list) or not 1 <= len(horizons) <= 2
                    or any(isinstance(value, bool) or not isinstance(value, int) or not 512 <= value <= 2048 for value in horizons)
                    or len(set(horizons)) != len(horizons)
                ):
                    raise ValueError("horizons must contain one or two distinct integers from 512 through 2048")
                recovery_steps = payload.get("recovery_steps", 256)
                if isinstance(recovery_steps, bool) or not isinstance(recovery_steps, int) or not 128 <= recovery_steps <= 1024:
                    raise ValueError("recovery_steps must be an integer from 128 through 1024")
                fire_seeds = payload.get("fire_seeds", [1001, 1002, 1003, 1004])
                if (
                    not isinstance(fire_seeds, list) or not 1 <= len(fire_seeds) <= 8
                    or any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31 for seed in fire_seeds)
                ):
                    raise ValueError("fire_seeds must contain 1 to 8 integers from 0 through 2^31-1")
                if not self.server.validation_lock.acquire(blocking=False):
                    raise ValueError("checkpoint evaluation is already running")
                try:
                    with self.server.lab_load_lock:
                        session = LabSession.from_run(run, device, checkpoint)
                    reports = [
                        session.validate_tree_candidate(
                            steps=horizon,
                            recovery_steps=recovery_steps,
                            fire_seeds=tuple(fire_seeds),
                            scope=scope,
                        )
                        for horizon in sorted(horizons)
                    ]
                finally:
                    self.server.validation_lock.release()
                report_values = [value["report"] for value in reports]
                self._json({
                    "run": run_name,
                    "checkpoint": checkpoint,
                    "model_kind": session.model_kind,
                    "scope": scope,
                    "horizons": sorted(horizons),
                    "recovery_steps": recovery_steps,
                    "fire_seeds": fire_seeds,
                    "accepted": all(bool(value["accepted"]) for value in report_values),
                    "worst_score": min(float(value["worst_score"]) for value in report_values),
                    "reports": reports,
                })
            elif self.path == "/api/lab/validate":
                def bounded_integer(name: str, default: int, maximum: int) -> int:
                    value = payload.get(name, default)
                    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
                        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
                    return value

                steps = bounded_integer("steps", 512, 2048)
                recovery_steps = bounded_integer("recovery_steps", 128, 1024)
                fire_seeds = payload.get("fire_seeds", [1001, 1002])
                if (
                    not isinstance(fire_seeds, list) or not 1 <= len(fire_seeds) <= 8
                    or any(isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31 for seed in fire_seeds)
                ):
                    raise ValueError("fire_seeds must contain 1 to 8 integers from 0 through 2^31-1")
                with self.server.lab_lock:
                    lab = self.server.lab
                if lab is None:
                    raise ValueError("open a checkpoint-backed run in the lab first")
                if not self.server.validation_lock.acquire(blocking=False):
                    raise ValueError("candidate validation is already running")
                try:
                    result = lab.validate_tree_candidate(
                        steps=steps, recovery_steps=recovery_steps, fire_seeds=tuple(fire_seeds),
                    )
                finally:
                    self.server.validation_lock.release()
                self._json(result)
            elif self.path == "/api/archive/save":
                method = str(payload.get("method", "manual"))
                parents = payload.get("parents", [])
                if not isinstance(parents, list) or not all(isinstance(value, str) for value in parents):
                    raise ValueError("parents must be a list of variant ids")
                with self.server.lab_lock:
                    lab = self.server.lab
                    if lab is None:
                        raise ValueError("open a checkpoint-backed run in the lab first")
                    genome = lab.pending_tree_genome or lab.active_tree_genome
                    environment = lab.environment_spec or EnvironmentSpec()
                    bound = lab.last_validation
                    report = lab.last_validation_report
                    if genome is not None and lab.active_tree_genome != genome:
                        raise ValueError("reset or place a seed to apply the staged genome, then grow it before archiving")
                    if lab.steps <= 0:
                        raise ValueError("grow the applied candidate before archiving so its final preview is meaningful")
                    if genome is None or report is None or not report.validated or not report.accepted or not isinstance(bound, dict):
                        raise ValueError("validate this exact candidate successfully before archiving")
                    if (
                        bound.get("checkpoint") != lab.checkpoint_name
                        or bound.get("checkpoint_sha256") != lab.checkpoint_sha256
                        or bound.get("genome") != genome.to_dict()
                        or bound.get("environment") != environment.to_dict()
                    ):
                        raise ValueError("the accepted validation belongs to a different genome, environment, or checkpoint")
                    run = _inside(self.server.project_root / "runs", lab.run_name)
                    checkpoint = find_checkpoint(run, lab.checkpoint_name)
                    if checkpoint is None:
                        raise ValueError("the validated checkpoint is no longer available")
                    _, target, target_materials = lab._target()
                    final_state = lab.state.detach().cpu().clone()
                    target = target.detach().cpu().clone()
                    target_materials = target_materials.detach().cpu().clone()
                    model_identity = {
                        "model_kind": lab.model_kind,
                        "class_name": type(lab.model).__name__,
                        "architecture": {
                            "state_channels": lab.layout.channels,
                            "model_width": getattr(lab.model, "hidden_layers", (int(lab.config.get("model_width", 32)),))[0],
                            "hidden_layers": list(getattr(lab.model, "hidden_layers", (int(lab.config.get("model_width", 32)),))),
                            "genome_size": int(getattr(lab.model, "genome_size", 0)),
                            "context_channels": int(getattr(lab.model, "context_channels", 0)),
                        },
                    }
                    novelty_threshold = float(lab.config.get("archive_novelty_threshold", 0.02))
                with self.server.archive_lock:
                    record = self.server.variant_archive.save(
                        genome=genome, environment=environment, checkpoint=checkpoint,
                        model_identity=model_identity, method=method, parents=parents,
                        validation=report, target_occupancy=target,
                        target_materials=target_materials, final_state=final_state,
                        novelty_threshold=novelty_threshold,
                        expected_checkpoint_sha256=lab.checkpoint_sha256,
                    )
                self._json(_variant_view(record), HTTPStatus.CREATED)
            elif self.path == "/api/archive/load":
                variant_id = payload.get("variant_id")
                if not isinstance(variant_id, str):
                    raise ValueError("variant_id must be a string")
                with self.server.archive_lock:
                    record = self.server.variant_archive.load(variant_id)
                with self.server.lab_lock:
                    lab = self.server.lab
                    if lab is None or lab.model_kind not in {"tree_family", "tree_gene"}:
                        raise ValueError("open a compatible tree-family checkpoint before loading a variant")
                    if getattr(lab.model, "context_channels", 0) != len(ENVIRONMENT_CHANNELS):
                        raise ValueError("the open checkpoint cannot receive this variant's environment")
                    checkpoint_name = lab.checkpoint_name
                    run = _inside(self.server.project_root / "runs", lab.run_name)
                    checkpoint = find_checkpoint(run, checkpoint_name)
                if checkpoint is None:
                    raise ValueError("the open checkpoint is no longer available")
                current_sha256 = _sha256_file(checkpoint)
                archived_sha256 = str(record.checkpoint_identity.get("sha256", ""))
                warning = None if current_sha256 == archived_sha256 else (
                    "Checkpoint mismatch: the genome and environment were loaded for cross-checkpoint experimentation, "
                    "not exact replay. Revalidate this candidate before archiving it again."
                )
                with self.server.lab_lock:
                    if self.server.lab is not lab or lab.checkpoint_name != checkpoint_name:
                        raise ValueError("the open lab changed while loading the variant; try again")
                    lab.set_tree_genome(record.genome.to_dict())
                    lab.set_environment(record.environment.to_dict())
                    lab.last_validation = None
                    lab.last_validation_report = None
                    summary = lab.summary()
                self._json({"variant": _variant_view(record), "lab": summary, "warning": warning})
            elif self.path == "/api/lab/action":
                action = str(payload.get("action", ""))

                def integer(name: str, default: int | None = None) -> int:
                    value = payload.get(name, default)
                    if isinstance(value, bool) or not isinstance(value, int):
                        raise ValueError(f"{name} must be an integer")
                    return value

                with self.server.lab_lock:
                    lab = self.server.lab
                    if lab is None:
                        raise ValueError("open a checkpoint-backed run in the lab first")
                    if action == "advance":
                        result = lab.advance(integer("steps", 1))
                    elif action == "reset":
                        result = lab.reset()
                    elif action == "clear":
                        result = lab.reset(clear=True)
                    elif action == "tree_genome":
                        value = payload.get("genome")
                        live_remodel = payload.get("live_remodel", False)
                        if not isinstance(value, dict) or not isinstance(live_remodel, bool):
                            raise ValueError("genome must be an object and live_remodel a boolean")
                        result = lab.set_tree_genome(value, live_remodel=live_remodel)
                    elif action in {"tree_random", "tree_mutate"}:
                        locked = payload.get("locked", [])
                        if not isinstance(locked, list) or not all(isinstance(name, str) for name in locked):
                            raise ValueError("locked must be a list of gene names")
                        seed = integer("seed")
                        if action == "tree_random":
                            result = lab.randomize_tree_genome(seed, locked=locked)
                        else:
                            strength = payload.get("strength")
                            if isinstance(strength, bool) or not isinstance(strength, (int, float)):
                                raise ValueError("strength must be a number")
                            result = lab.mutate_tree_genome(float(strength), seed, locked=locked)
                    elif action == "tree_interpolate":
                        left, right, amount = payload.get("left"), payload.get("right"), payload.get("amount")
                        if not isinstance(left, dict) or not isinstance(right, dict) or isinstance(amount, bool) or not isinstance(amount, (int, float)):
                            raise ValueError("left/right must be genomes and amount must be a number")
                        result = lab.interpolate_tree_genome(left, right, float(amount))
                    elif action == "environment":
                        value = payload.get("environment")
                        if not isinstance(value, dict):
                            raise ValueError("environment must be an object")
                        result = lab.set_environment(value)
                    elif action in {"seed", "erase"}:
                        view = str(payload.get("view", "slice"))
                        row, column = integer("row"), integer("column")
                        layer = integer("layer", 0)
                        result = lab.place_seed(view, row, column, layer) if action == "seed" else lab.erase(
                            view, row, column, layer, integer("radius", 2),
                        )
                    else:
                        raise ValueError("unknown lab action")
                    self._json(result)
            elif self.path in {"/api/pause", "/api/resume"}:
                with self.server.jobs_lock:
                    job = self.server.jobs.get(str(payload.get("job", "")))
                    if job is None:
                        raise ValueError("unknown job")
                    _set_job_paused(job, self.path == "/api/pause")
                    self._json(_job_view(job))
            elif self.path == "/api/stop":
                job_id = str(payload.get("job", ""))
                with self.server.jobs_lock:
                    job = self.server.jobs.get(job_id)
                    if not job:
                        raise ValueError("unknown job")
                    if job["process"].poll() is None:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/PID", str(job["process"].pid), "/T", "/F"],
                                capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                            )
                        else:
                            try:
                                os.killpg(job["process"].pid, signal.SIGTERM)
                                if job.get("paused"):
                                    # A stopped process must continue to deliver
                                    # its pending SIGTERM, including its children.
                                    os.killpg(job["process"].pid, signal.SIGCONT)
                            except ProcessLookupError:
                                pass  # The job finished between the status check and Stop.
                        job["stop_requested"] = True
                    self._json(_job_view(job))
            else:
                raise FileNotFoundError
        except InvalidRequestToken as error:
            self._json({"error": str(error), "token": self.server.token}, HTTPStatus.FORBIDDEN)
        except PermissionError as error:
            self._json({"error": str(error)}, HTTPStatus.FORBIDDEN)
        except FileNotFoundError:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except (json.JSONDecodeError, OSError, RuntimeError, ValueError) as error:
            self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>MorphoVoxel Workbench</title><style>
:root{color-scheme:light dark;--bg:#f6f6f3;--surface:#ffffff;--surface-2:#f1f1ed;--line:#e7e6e1;--border:#d6d5cf;--text:#1b1e1a;--muted:#5f655d;--accent:#2f7d4f;--accent-ink:#ffffff;--danger:#b3261e;--warn:#8a5a00;--stage-top:#fdfdfb;--stage-bottom:#e8eae4;--tip-bg:#1f2420;--tip-ink:#f2f4f1;--c-specialist:#3a62b0;--c-family:#7b4db3;--c-regeneration:#b03a67;--c-environment:#0e7366;--c-neutral:#5a636c;--c-grow:#286f44;--c-edit:#9a5a22;--s-running:#2a7347;--s-paused:#8a5a00;--s-done:#5a636c;--s-failed:#b3261e;--s-stopped:#61665f;--trunk:#6d4c41;--branch:#c8a27c;--leaf:#5cb85c;--c:var(--c-neutral);--radius:12px;--radius-sm:8px;--font:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;--mono:ui-monospace,SFMono-Regular,Menlo,monospace;--shadow:0 1px 2px rgba(24,28,22,.05),0 4px 16px rgba(24,28,22,.05);--hover:color-mix(in srgb,var(--text) 5%,transparent);--accent-soft:color-mix(in srgb,var(--accent) 11%,transparent);--danger-soft:color-mix(in srgb,var(--danger) 9%,transparent);--warn-soft:color-mix(in srgb,var(--warn) 11%,transparent);--ring:0 0 0 3px color-mix(in srgb,var(--accent) 28%,transparent)}
@media (prefers-color-scheme:dark){:root{--bg:#0f1210;--surface:#171a18;--surface-2:#1e2220;--line:#262a27;--border:#363c37;--text:#e6e9e4;--muted:#9da59c;--accent:#6cc58f;--accent-ink:#0d1a12;--danger:#f2b8b5;--warn:#f0c36a;--stage-top:#1d221e;--stage-bottom:#111412;--tip-bg:#e6e9e4;--tip-ink:#141814;--c-specialist:#93b2f0;--c-family:#c6a8f1;--c-regeneration:#f19dbd;--c-environment:#6ccfbe;--c-neutral:#a7b0b8;--c-grow:#6cc58f;--c-edit:#e3a36b;--s-running:#6cc58f;--s-paused:#f0c36a;--s-done:#a7b0b8;--s-failed:#f2b8b5;--s-stopped:#9da59c;--shadow:0 1px 2px rgba(0,0,0,.35),0 6px 18px rgba(0,0,0,.2)}}
[data-stage=specialist]{--c:var(--c-specialist)}[data-stage=family]{--c:var(--c-family)}[data-stage=regeneration]{--c:var(--c-regeneration)}[data-stage=environment]{--c:var(--c-environment)}[data-stage=experiments],[data-stage=inspect],[data-stage=overview]{--c:var(--c-neutral)}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 var(--font);-webkit-font-smoothing:antialiased}button,input,select,textarea{font:inherit;color:inherit}h1,h2,h3{margin:0;line-height:1.25}p{margin:0}code,pre,textarea{font-family:var(--mono)}code{font-size:.9em;padding:1px 4px;border-radius:4px;background:var(--surface-2)}a{color:var(--accent)}
.sr-only{position:absolute!important;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
.skip{position:absolute;left:16px;top:-60px;z-index:30;padding:8px 14px;border-radius:var(--radius-sm);background:var(--accent);color:var(--accent-ink);font-weight:600;text-decoration:none}.skip:focus{top:12px}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.shell{display:grid;grid-template-columns:224px minmax(0,1fr);min-height:100vh}
.side{position:sticky;top:0;height:100vh;overflow-y:auto;display:flex;flex-direction:column;padding:22px 12px 16px;border-right:1px solid var(--line);background:var(--bg)}
.brand{display:flex;align-items:center;gap:10px;padding:0 8px 20px}.mark{flex:none;width:32px;height:32px;border-radius:9px;display:grid;place-items:center;background:var(--surface);box-shadow:var(--shadow)}.brand b{display:block;font-size:14px;letter-spacing:-.01em}.brand small{display:block;color:var(--muted);font-size:12px}
.btn.menu-toggle{display:none;margin-left:auto}
.nav{display:flex;flex-direction:column;gap:1px}.nav button{display:flex;align-items:center;gap:10px;width:100%;min-height:34px;padding:6px 10px;border:0;border-radius:var(--radius-sm);background:transparent;color:var(--muted);font-weight:500;text-align:left;cursor:pointer;transition:background .12s,color .12s}.nav button:hover{background:var(--hover);color:var(--text)}.nav button.active{background:var(--surface);color:var(--text);font-weight:600;box-shadow:var(--shadow)}
.mk{flex:none;display:inline-grid;place-items:center;width:20px;height:20px;border-radius:6px;background:color-mix(in srgb,var(--c) 13%,transparent);color:var(--c);font-size:11px;font-weight:700;line-height:1}.nav button.active .mk:not(.dot):not(.home):not(.all){background:var(--c);color:var(--surface)}
.mk.dot,.mk.home,.mk.all{background:none}.mk.dot::before{content:"";width:7px;height:7px;border-radius:50%;background:var(--c)}.mk.home::before{content:"";width:10px;height:10px;border-radius:3px;box-shadow:inset 0 0 0 1.5px var(--muted)}.mk.all::before{content:"";width:12px;height:12px;border-radius:50%;background:conic-gradient(var(--c-specialist) 0 25%,var(--c-family) 0 50%,var(--c-regeneration) 0 75%,var(--c-environment) 0)}
.nav-label{margin:18px 10px 6px;color:var(--muted);font-size:11px;font-weight:600;letter-spacing:.07em;text-transform:uppercase}
.main{min-width:0;width:100%;max-width:1440px;padding:30px 40px 64px}.main:focus{outline:none}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:12px 24px;margin-bottom:24px}.top-text{min-width:0}
.eyebrow{margin:0 0 4px;color:var(--c);font-size:11.5px;font-weight:600;letter-spacing:.06em;text-transform:uppercase}
.title-row{display:flex;align-items:center;gap:8px;min-width:0}
.top h1{font-size:22px;font-weight:650;letter-spacing:-.015em}.lead{margin-top:4px;max-width:80ch;color:var(--muted)}
.counts{display:flex;flex-wrap:wrap;gap:4px 16px;justify-content:flex-end;color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums}.counts span:empty{display:none}.counts .busy{color:var(--s-running);font-weight:600}
.workspace-page{display:none}.workspace-page.active{display:block}
.panel{min-width:0;background:var(--surface);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow)}
.panel-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 12px;padding:16px 20px 4px}.panel-head>div{min-width:0}.panel-head h2{font-size:15px;font-weight:600;overflow-wrap:anywhere}
.panel-body{padding:14px 20px 20px}
.badge{display:inline-block;max-width:60%;padding:2px 9px;border-radius:99px;background:var(--surface-2);color:var(--muted);font-size:12px;font-weight:500;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.badge.failed{background:var(--danger-soft);color:var(--danger)}.badge.ok{background:var(--accent-soft);color:var(--s-running)}
.chip{display:inline-flex;align-items:center;gap:5px;max-width:100%;padding:1px 8px 1px 7px;border-radius:99px;background:color-mix(in srgb,var(--c) 11%,transparent);color:var(--c);font-size:11.5px;font-weight:600;line-height:18px;white-space:nowrap}.chip::before{content:"";flex:none;width:6px;height:6px;border-radius:50%;background:currentColor}.chip:empty{display:none}
.state{--s:var(--s-done);display:inline-flex;align-items:center;gap:6px;color:var(--s);font-size:12px;font-weight:600;white-space:nowrap}.state::before{content:"";flex:none;width:8px;height:8px;border-radius:50%;background:currentColor}
.state.running,.job[data-status=running]{--s:var(--s-running)}.state.running::before{animation:pulse 1.6s ease-in-out infinite}
.state.paused,.job[data-status=paused]{--s:var(--s-paused)}.state.paused::before{width:8px;border-radius:1px;background:linear-gradient(90deg,currentColor 0 35%,transparent 35% 65%,currentColor 65%)}
.state.failed,.job[data-status=failed]{--s:var(--s-failed)}.state.failed::before{content:"✕";width:auto;height:auto;background:none;font-size:11px;line-height:1}
.state.stopped,.job[data-status=stopped]{--s:var(--s-stopped)}.state.stopped::before{border-radius:2px}
.state.complete::before{content:"✓";width:auto;height:auto;background:none;font-size:12px;line-height:1}.state.ended::before{background:none;box-shadow:inset 0 0 0 1.5px currentColor}
@keyframes pulse{50%{opacity:.3}}
.status{display:inline-block;color:var(--s-running);font-size:12px;font-weight:600}.status.failed{color:var(--danger)}td.status{display:table-cell}
.field{min-width:0;margin:0 0 14px}.field>label,.field-label{display:block;margin-bottom:6px;font-size:13px;font-weight:500}.field[hidden]{display:none}
.label-row{display:flex;align-items:center;gap:6px;min-width:0;min-height:20px;margin-bottom:6px}.label-row>label,.label-row>.field-label{margin:0;font-size:13px;font-weight:500}.label-row .check{margin:0}
.opt{color:var(--muted);font-weight:400}
.hint{margin-top:6px;color:var(--muted);font-size:12px;line-height:1.45}
input,select,textarea{width:100%;min-height:36px;padding:7px 10px;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--surface);color:var(--text);transition:border-color .12s,box-shadow .12s}
/* Own chevron, inset like the text, instead of the native arrow at the edge. */
select{-webkit-appearance:none;appearance:none;padding-right:32px;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 12'%3E%3Cpath d='M3 4.5 6 7.5 9 4.5' fill='none' stroke='%235f655d' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 9px center;background-size:12px 12px;cursor:pointer}
@media (prefers-color-scheme:dark){select{background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 12'%3E%3Cpath d='M3 4.5 6 7.5 9 4.5' fill='none' stroke='%239da59c' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E")}}
input:not([type=range]):not([type=checkbox]):hover,select:hover,textarea:hover{border-color:color-mix(in srgb,var(--text) 28%,var(--border))}
input:not([type=range]):not([type=checkbox]):focus,select:focus,textarea:focus{outline:none;border-color:var(--accent);box-shadow:var(--ring)}
input[type=range]{min-height:24px;padding:0;border:0;background:transparent;accent-color:var(--accent)}input[type=checkbox]{flex:none;width:16px;height:16px;min-height:0;margin:2px 0 0;accent-color:var(--accent)}
input:disabled,select:disabled,textarea:disabled{opacity:.55;cursor:not-allowed}
textarea{min-height:280px;resize:vertical;font-size:12px;line-height:1.55}
.check{display:flex;align-items:flex-start;gap:8px;margin:0 0 4px;font-weight:500;cursor:pointer}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;min-height:36px;padding:6px 14px;border:1px solid var(--border);border-radius:var(--radius-sm);background:var(--surface);color:var(--text);font-weight:500;line-height:1.2;text-align:center;cursor:pointer;transition:background .12s,border-color .12s,color .12s,box-shadow .12s}
.btn:hover{background:var(--surface-2);border-color:color-mix(in srgb,var(--text) 22%,var(--border))}.btn:active{transform:translateY(.5px)}
.btn.primary{border-color:var(--accent);background:var(--accent);color:var(--accent-ink);font-weight:600;box-shadow:0 1px 2px rgba(0,0,0,.08)}.btn.primary:hover{background:color-mix(in srgb,var(--accent) 88%,var(--text))}
.btn.ghost{border-color:transparent;background:transparent;color:var(--muted)}.btn.ghost:hover{background:var(--hover);color:var(--text)}
.btn.danger{border-color:transparent;background:transparent;color:var(--danger)}.btn.danger:hover{background:var(--danger-soft)}
.btn.small{min-height:28px;padding:3px 10px;font-size:12px}.btn:disabled{opacity:.45;cursor:not-allowed;transform:none}.btn:disabled:hover{background:var(--surface);border-color:var(--border)}.btn.primary:disabled:hover{background:var(--accent);border-color:var(--accent)}.btn.ghost:disabled:hover,.btn.danger:disabled:hover{background:transparent;border-color:transparent}
.actions,.lab-toolbar,.sub-actions{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.sub-actions{margin:12px 0}
.form-actions{margin-top:20px}
.help{position:relative;flex:none;display:inline-grid;place-items:center;width:18px;height:18px;padding:0;border:1px solid var(--border);border-radius:50%;background:transparent;color:var(--muted);font-size:11px;font-weight:700;line-height:1;cursor:help;transition:background .12s,color .12s,border-color .12s}.help::after{content:"";position:absolute;inset:-8px}
.help:hover,.help[aria-expanded=true]{border-color:var(--accent);background:var(--accent-soft);color:var(--accent)}
.tip-text{display:none}.tip-text.open{display:block;position:fixed;z-index:60;width:max-content;max-width:min(320px,calc(100vw - 32px));padding:8px 11px;border-radius:var(--radius-sm);background:var(--tip-bg);color:var(--tip-ink);font-size:12.5px;font-weight:400;line-height:1.45;letter-spacing:0;text-transform:none;text-align:left;box-shadow:0 8px 28px rgba(0,0,0,.22);pointer-events:none}.tip-text code{background:color-mix(in srgb,var(--tip-ink) 16%,transparent);color:inherit}
details.more{margin:4px 0 0}
details.more>summary,.run-preset>summary{display:flex;align-items:center;gap:8px;width:fit-content;max-width:100%;min-height:32px;padding:4px 8px 4px 2px;border-radius:6px;color:var(--muted);font-size:13px;font-weight:500;list-style:none;cursor:pointer;transition:color .12s}
details.more>summary::-webkit-details-marker,.run-preset>summary::-webkit-details-marker,.lab-section>summary::-webkit-details-marker{display:none}
details.more>summary::before{content:"";flex:none;width:6px;height:6px;margin:0 3px 0 2px;border-right:1.5px solid currentColor;border-bottom:1.5px solid currentColor;transform:rotate(-45deg);transition:transform .15s}
details.more[open]>summary::before{transform:rotate(45deg)}
details.more>summary:hover,details.more[open]>summary{color:var(--text)}details.more>summary small{font-weight:400;color:var(--muted)}
.more-body{margin:4px 0 8px 5px;padding:6px 0 2px 16px;border-left:1px solid var(--line)}
.cat+.cat{margin-top:18px;padding-top:18px;border-top:1px solid var(--line)}
.cat-label{display:flex;align-items:center;gap:8px;margin:0 0 12px;color:var(--muted);font-size:11px;font-weight:600;letter-spacing:.07em;text-transform:uppercase}.cat-label i{flex:none;width:8px;height:8px;border-radius:50%;background:var(--c)}.cat-label i.ring{background:none;box-shadow:inset 0 0 0 1.5px var(--muted)}
.cat[data-cat=run],.cat[data-cat=open]{--c:var(--c-neutral)}.cat[data-cat=grow]{--c:var(--c-grow)}.cat[data-cat=edit]{--c:var(--c-edit)}
.row2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 14px;align-items:start}.check-field .label-row{min-height:36px;margin:26px 0 0}
.lab-note{margin:0 0 14px;padding:8px 12px;border-radius:var(--radius-sm);background:var(--surface-2);color:var(--muted);font-size:13px}
.lab-note.pending{background:var(--warn-soft);color:var(--warn)}.lab-note.active{background:var(--accent-soft);color:var(--text)}
.warning{margin-top:14px;padding:8px 12px;border-radius:var(--radius-sm);background:var(--warn-soft);color:var(--warn);font-size:13px}.warning:empty{display:none}
.lab-stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px 14px;margin:14px 0 6px}
.lab-stat{min-width:0;padding:0;border:0;background:none;text-align:left}
.lab-stat b{display:block;overflow:hidden;font-size:15px;font-weight:600;font-variant-numeric:tabular-nums;text-overflow:ellipsis;white-space:nowrap}.lab-stat small{display:block;color:var(--muted);font-size:11px;line-height:1.3}
.lab-hidden{display:none!important}
.empty{grid-column:1/-1;padding:28px 16px;color:var(--muted);text-align:center}
.toast{position:fixed;right:24px;bottom:24px;z-index:40;display:none;max-width:min(440px,calc(100vw - 32px));padding:12px 16px;border-radius:var(--radius-sm);background:var(--text);color:var(--bg);box-shadow:0 8px 28px rgba(0,0,0,.2)}.toast.error{background:var(--danger);color:var(--bg)}
.hero{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:32px;align-items:center;padding:4px 0 28px}.hero-art{display:block;width:96px;height:auto}.hero h2{margin-bottom:6px;font-size:19px;font-weight:650;letter-spacing:-.01em}.hero p{max-width:66ch;color:var(--muted)}.hero .actions{margin-top:18px}
.section-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px 12px;margin:8px 0 12px}.section-head+.steps{margin-top:0}.section-title{color:var(--muted);font-size:11px;font-weight:600;letter-spacing:.07em;text-transform:uppercase}.section-sub{color:var(--muted);font-size:13px}
.steps{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:0 0 28px;padding:0;list-style:none}.steps.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.step{position:relative;display:flex;flex-direction:column;align-items:flex-start;gap:6px;width:100%;height:100%;padding:16px 16px 18px;border:1px solid var(--line);border-radius:var(--radius);background:var(--surface);box-shadow:var(--shadow);color:var(--text);text-align:left;cursor:pointer;transition:border-color .15s,box-shadow .15s}
.step:hover{border-color:color-mix(in srgb,var(--c) 45%,var(--line));box-shadow:0 1px 2px rgba(0,0,0,.05),0 8px 22px rgba(0,0,0,.07)}.step strong{font-size:14px;font-weight:600}.step>span:not(.mk){color:var(--muted);font-size:13px}
.step::after{content:"→";position:absolute;top:14px;right:16px;color:var(--muted);transition:transform .15s,color .15s}.step:hover::after{color:var(--c);transform:translateX(2px)}
.glossary{max-width:880px}.glossary dl{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:8px 20px;margin:4px 0 0}.glossary dt{font-weight:600}.glossary dd{margin:0;color:var(--muted)}
.training-layout{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:20px;align-items:start}.training-layout .results{grid-column:1/-1}
.quick-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px 16px;padding-top:4px}.quick-wide{grid-column:1/-1;margin:0}
.slider{min-width:0}.slider-head{display:flex;align-items:center;justify-content:space-between;gap:8px}.slider-head .label-row{margin:0}.slider-head label,.slider-head>span{font-size:13px;font-weight:500}.slider output{color:var(--muted);font-size:12px;font-variant-numeric:tabular-nums;text-align:right}.slider input{margin-top:4px}
.field.slider{margin-bottom:12px}
.run-tools{padding:10px 20px 4px}.run-tools input{background:var(--surface-2);border-color:transparent}.run-tools input:hover{border-color:var(--border)}
.run-list{max-height:min(760px,calc(100vh - 200px));overflow:auto;padding:4px 10px 14px}
.list-label{margin:12px 10px 6px;color:var(--muted);font-size:11px;font-weight:600;letter-spacing:.07em;text-transform:uppercase}
.run-row{position:relative;min-width:0}.run-row+.run-row::before{content:"";position:absolute;left:10px;right:10px;top:0;border-top:1px solid var(--line)}.run-row:hover::before,.run-row:hover+.run-row::before,.run-row.active::before,.run-row.active+.run-row::before{border-color:transparent}
.run-open{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;width:100%;min-height:46px;padding:8px 48px 8px 12px;border:0;border-radius:var(--radius-sm);background:transparent;color:var(--text);text-align:left;cursor:pointer;transition:background .12s}
.run-open:hover{background:var(--hover)}.run-row.active .run-open{background:color-mix(in srgb,var(--c) 9%,transparent)}.run-row.active::after{content:"";position:absolute;left:0;top:10px;height:26px;width:3px;border-radius:2px;background:var(--c)}
.run-name{flex:1 1 200px;min-width:0;font-size:13.5px;font-weight:600;overflow-wrap:anywhere}.run-meta{display:flex;flex-wrap:wrap;align-items:center;gap:4px 12px;color:var(--muted);font-size:12px}
.ckpt{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}.ckpt::before{content:"";flex:none;width:7px;height:7px;border-radius:50%;box-shadow:inset 0 0 0 1.5px currentColor}.ckpt.ok{color:var(--text)}.ckpt.ok::before{background:var(--accent);box-shadow:none}
.run-preset>summary{position:absolute;top:7px;right:6px;justify-content:center;width:32px;height:32px;min-height:0;padding:0;color:var(--muted);font-size:16px;letter-spacing:1px}.run-preset>summary:hover,.run-preset[open]>summary{background:var(--surface-2);color:var(--text)}
.run-preset-body{margin:2px 10px 12px 12px;padding:12px 14px;border-radius:var(--radius-sm);background:var(--surface-2);color:var(--muted);font-size:12px}.run-preset-body b{display:block;margin-bottom:6px;color:var(--text)}
.run-preset dl{display:grid;grid-template-columns:auto minmax(0,1fr);gap:2px 12px;margin:0 0 12px}.run-preset dt{color:var(--muted)}.run-preset dd{margin:0;color:var(--text);overflow-wrap:anywhere}
.job{--s:var(--s-done);position:relative;min-width:0;margin:2px 0 10px;padding:12px 12px 8px 16px;border-radius:var(--radius-sm);background:color-mix(in srgb,var(--s) 6%,var(--surface))}.job::before{content:"";position:absolute;left:0;top:10px;bottom:10px;width:3px;border-radius:2px;background:var(--s)}
.job-row{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px 12px}.job-title{display:flex;flex-wrap:wrap;align-items:center;gap:4px 10px;min-width:0}.job-title b{font-size:13.5px;overflow-wrap:anywhere}.job .actions{gap:2px}
.job .lab-stats{margin:10px 0 4px}.live-view{margin:10px 0 0}.live-view img{display:block;width:100%;height:200px;border-radius:var(--radius-sm);background:#0b0d0c;object-fit:contain}.live-view figcaption{padding:4px 0;color:var(--muted);font-size:12px}
.job details.more{margin-top:2px}
pre{margin:6px 0 0;max-height:200px;overflow:auto;padding:10px 12px;border-radius:var(--radius-sm);background:var(--surface-2);color:var(--text);font-size:12px;white-space:pre-wrap;word-break:break-word}.job pre{background:var(--surface)}
.result-head .title-row{flex-wrap:wrap}.quiet{color:var(--muted);font-size:12px}
.result-actions{margin-bottom:16px}.result-actions .hint{margin:0}
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(240px,100%),1fr));gap:16px}
.media{margin:0;min-width:0}.media img{display:block;width:100%;height:232px;border-radius:var(--radius-sm);background:#0b0d0c;object-fit:contain}.media figcaption{padding:6px 2px 0;color:var(--muted);font-size:12px;overflow-wrap:anywhere}
.table-wrap{max-height:440px;overflow:auto;margin-top:8px;border:1px solid var(--line);border-radius:var(--radius-sm)}
caption{padding:8px 10px;background:var(--surface);font-weight:600;text-align:left}table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums}th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:var(--surface-2);font-weight:600}
.lab-layout{display:grid;grid-template-columns:minmax(300px,360px) minmax(0,1fr);gap:24px;align-items:start}
.lab-controls{padding:18px 20px 20px}.viewer-head{display:flex;align-items:center;justify-content:space-between;gap:8px 12px;margin-bottom:16px}.viewer-head h2{font-size:15px;font-weight:600}
.model-summary{display:flex;flex-wrap:wrap;align-items:baseline;gap:2px 8px;margin:12px 0 0;color:var(--muted);font-size:12px}.model-summary b{color:var(--text);font-weight:600;overflow-wrap:anywhere}
.utility-launchers{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:14px}
.lab-stage{position:sticky;top:24px;display:grid;grid-template-columns:minmax(0,1fr) 168px;gap:16px;align-items:start;min-width:0}
.lab-canvas-wrap{position:relative;overflow:hidden;border-radius:16px;background:radial-gradient(120% 95% at 50% 28%,var(--stage-top),var(--stage-bottom));box-shadow:var(--shadow),inset 0 0 0 1px var(--line)}
.lab-canvas-wrap canvas{display:block;width:100%;aspect-ratio:1;image-rendering:pixelated;cursor:crosshair;touch-action:none}.lab-canvas-wrap canvas.voxel-mode{cursor:grab}.lab-canvas-wrap canvas.voxel-mode:active{cursor:grabbing}.lab-canvas-wrap canvas.voxel-mode.edit-mode{cursor:crosshair}.lab-canvas-wrap canvas:focus-visible{outline-offset:-3px;border-radius:16px}
.lab-empty{position:absolute;inset:0;display:grid;place-content:center;gap:6px;padding:24px;color:var(--muted);text-align:center;pointer-events:none}.lab-empty b{color:var(--text);font-size:15px;font-weight:600}.lab-empty[hidden]{display:none}
.lab-help{grid-column:1/-1;color:var(--muted);font-size:12px}
.target-preview{min-width:0}
.target-preview-head{display:flex;flex-direction:column;gap:0;margin-bottom:8px;color:var(--muted);font-size:12px}.target-preview-head .label-row{margin:0}.target-preview-head b{color:var(--text);font-weight:600;overflow-wrap:anywhere}
.target-frame{position:relative}.target-frame canvas{display:block;width:100%;aspect-ratio:1;border-radius:12px;background:radial-gradient(120% 95% at 50% 28%,var(--stage-top),var(--stage-bottom));box-shadow:inset 0 0 0 1px var(--line)}.target-frame .lab-empty{padding:10px;font-size:12px}
.lab-section{border:0;background:none}.lab-section>summary{padding:12px 0;font-weight:600;cursor:pointer}.lab-section-body{padding:4px 0 0}
.compact-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 16px}
.gene-head{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:2px 12px;margin:6px 0 10px}
.gene-grid,.environment-grid{display:grid;gap:6px;margin-bottom:16px}
.gene-row{display:grid;grid-template-columns:minmax(110px,160px) minmax(0,1fr) 76px 62px;gap:10px;align-items:center}.gene-row>span:first-child{font-size:13px}
.gene-row input[type=number]{min-height:30px;padding:4px 6px;font-variant-numeric:tabular-nums}
.gene-lock{display:inline-flex;align-items:center;gap:5px;margin:0;color:var(--muted);font-size:12px;cursor:pointer}.gene-lock input{margin:0}
.slot-state{margin:8px 0;color:var(--muted);font-size:12px}
.json-file{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0)}
.evaluation-controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:0 16px}
.evaluation-summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px 16px;margin:20px 0 16px;padding:14px 0;border-block:1px solid var(--line)}.evaluation-summary>div{min-width:0}
.evaluation-summary b{display:block;color:var(--s-running);font-size:20px;font-weight:650;overflow-wrap:anywhere}.evaluation-summary .failed{color:var(--danger)}.evaluation-summary small{color:var(--muted)}
.evaluation-report{margin-top:18px}.evaluation-report h3{font-size:13.5px;font-weight:600}.evaluation-report .lab-section>summary{padding:10px 0 4px;font-size:13px;color:var(--danger)}
#evaluationResults{margin-top:20px}#evaluationResults>.lab-note{margin-top:16px}
.archive-filters{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(200px,100%),1fr));gap:0 16px;align-items:end}.archive-filters .btn{margin-bottom:14px}
.archive-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(250px,100%),1fr));gap:24px 20px;margin-top:20px}
.variant-card{min-width:0}.variant-card h3{font-size:14px;font-weight:600}
.variant-meta{margin:2px 0 10px;color:var(--muted);font-size:12px;overflow-wrap:anywhere}
.variant-previews{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:10px}.variant-previews figure{margin:0;overflow:hidden}
.variant-previews img{display:block;width:100%;aspect-ratio:1;border-radius:var(--radius-sm);background:#0b0d0c;object-fit:contain;image-rendering:pixelated}.variant-previews figcaption{padding:4px 2px 0;color:var(--muted);font-size:11px}
.utility-window .side,.utility-window .top{display:none}.utility-window .shell{display:block}.utility-window .main{max-width:760px;margin:auto;padding:24px 16px 48px}
.utility-window .workspace-page{display:none!important}.utility-window #utilityPage.active{display:block!important}
.utility-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:18px}.utility-head h2{font-size:20px;font-weight:650}.utility-head p{margin-top:4px;color:var(--muted)}.utility-head p.eyebrow{margin:0 0 4px;color:var(--c-edit)}.utility-head .btn{flex:none;white-space:nowrap}
.utility-panel{padding:18px 20px 20px}
#utilityContent>.lab-section{display:block!important}#utilityContent>.lab-section>summary{display:none}#utilityContent>.lab-section>.lab-section-body{padding:0}
@media(max-width:1200px){.lab-stage{grid-template-columns:minmax(0,1fr)}.target-preview{max-width:240px}.steps{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:1040px){.main{padding:26px 24px 56px}.training-layout,.lab-layout{grid-template-columns:minmax(0,1fr)}.lab-stage{position:static;order:-1}}
@media(max-width:900px){.shell{display:block}.side{position:sticky;top:0;z-index:20;height:auto;padding:10px 16px;border-right:0;border-bottom:1px solid var(--line);background:color-mix(in srgb,var(--bg) 92%,transparent);-webkit-backdrop-filter:blur(8px);backdrop-filter:blur(8px)}.brand{padding:0}.btn.menu-toggle{display:inline-flex}.nav{display:none;max-height:calc(100vh - 64px);overflow-y:auto;padding:8px 0 6px}.side.menu-open .nav{display:flex}.main{padding:20px 16px 48px}.top{flex-direction:column;align-items:flex-start;gap:8px;margin-bottom:20px}.counts{justify-content:flex-start}.run-list{max-height:560px}}
@media(max-width:560px){.top h1{font-size:20px}.hero{display:block;padding-bottom:20px}.hero-art{display:none}.steps,.steps.three{grid-template-columns:minmax(0,1fr);gap:8px}.step{display:grid;grid-template-columns:auto minmax(0,1fr);gap:2px 12px;padding:12px 40px 12px 14px}.step>.mk{grid-row:span 2}.step::after{top:50%;transform:translateY(-50%)}.step:hover::after{transform:translate(2px,-50%)}.panel-head{padding:14px 16px 2px}.panel-body{padding:12px 16px 16px}.lab-controls,.utility-panel{padding:16px}.run-tools{padding:10px 16px 4px}.run-list{padding:4px 6px 12px}.run-open{padding-left:10px}.compact-grid,.quick-grid,.row2{grid-template-columns:minmax(0,1fr)}.check-field .label-row{min-height:0;margin:0}.lab-stats,.evaluation-summary{grid-template-columns:repeat(2,minmax(0,1fr))}.gene-row{grid-template-columns:minmax(0,1fr) 72px 62px;gap:4px 10px}.gene-row>span:first-child{grid-column:1/-1}.gene-row>span:last-child:empty{display:none}.glossary dl{grid-template-columns:1fr;gap:2px}.glossary dd{margin-bottom:8px}.target-preview{display:grid;grid-template-columns:104px minmax(0,1fr);grid-template-areas:"frame head";gap:4px 14px;align-items:center;max-width:none}.target-preview-head{grid-area:head;margin:0}.target-frame{grid-area:frame}.toast{right:16px;bottom:16px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{transition:none!important;animation:none!important;scroll-behavior:auto!important}}
.help[hidden]{display:none}.tip-text.open{pointer-events:auto}
.hint.error{color:var(--warn);font-weight:500}
.run-preset-body .quiet{margin:-4px 0 10px}
</style></head><body data-stage="overview"><a class="skip" href="#main">Skip to content</a><div class="shell">
<header class="side"><div class="brand"><span class="mark" aria-hidden="true"><svg viewBox="0 0 24 24" width="20" height="20"><path d="M12 2.5 20.5 7 12 11.5 3.5 7z" fill="#5cb85c"/><path d="M3.5 7 12 11.5v10L3.5 17z" fill="#6d4c41"/><path d="M20.5 7 12 11.5v10l8.5-4.5z" fill="#c8a27c"/></svg></span><div><b>MorphoVoxel</b><small>Training workbench</small></div><button class="btn ghost menu-toggle" id="menuToggle" type="button" aria-expanded="false" aria-controls="siteNav">Menu</button></div>
<nav class="nav" id="siteNav" aria-label="Workbench pages"><button type="button" class="active" data-page="overview" aria-current="page"><span class="mk home" aria-hidden="true"></span>Overview</button>
<div class="nav-label" aria-hidden="true">Train</div><button type="button" class="nav-step" data-page="specialist" data-stage="specialist"><span class="mk">1</span>Specialist</button><button type="button" class="nav-step" data-page="family" data-stage="family"><span class="mk">2</span>Tree family</button><button type="button" class="nav-step" data-page="regeneration" data-stage="regeneration"><span class="mk">3</span>Regeneration</button><button type="button" class="nav-step" data-page="environment" data-stage="environment"><span class="mk">4</span>Environment</button><button type="button" data-page="pipeline" data-stage="experiments"><span class="mk all" aria-hidden="true"></span>Full pipeline</button>
<div class="nav-label" aria-hidden="true">Inspect</div><button type="button" data-page="checkpoints" data-stage="inspect" id="labNav"><span class="mk dot" aria-hidden="true"></span>View Checkpoints</button><button type="button" data-page="evaluation" data-stage="inspect"><span class="mk dot" aria-hidden="true"></span>Stability Evaluation</button><button type="button" data-page="archive" data-stage="inspect"><span class="mk dot" aria-hidden="true"></span>Variant Archive</button></nav></header>
<main class="main" id="main" tabindex="-1"><div class="top"><div class="top-text"><p class="eyebrow" id="pageEyebrow">Start here</p><div class="title-row"><h1 id="pageTitle">Overview</h1><button type="button" class="help" id="pageHelpButton" aria-label="About this page" aria-describedby="pageHelp" aria-controls="pageHelp" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="pageHelp"></span></div><p class="lead" id="pageLead">Grow 3D trees from a single cell, then watch, damage and test them.</p></div><div class="counts" role="status" aria-live="polite" aria-label="Workbench status"><span id="deviceStatus">Detecting hardware…</span><span id="runCount">Loading runs…</span><span id="jobCount"></span></div></div>
<div class="workspace">

<section class="workspace-page" id="overviewPage" aria-labelledby="pageTitle">
<div class="hero"><div><h2>Grow a tree from one cell</h2><p>Every voxel in a 16×16×16 grid runs the same small neural network and sees only its 26 neighbours. Training teaches that shared rule to grow a tree, hold its shape and repair damage.</p><div class="actions"><button type="button" class="btn primary" data-goto="specialist">Train a specialist</button><button type="button" class="btn" data-goto="checkpoints">Open a checkpoint</button></div></div><svg class="hero-art" viewBox="0 0 86 130" aria-hidden="true" stroke="rgba(0,0,0,.18)" stroke-width=".6" stroke-linejoin="round"><path d="M35.2 98.5L43.0 103.0L35.2 107.5L27.4 103.0Z" fill="#8a6a5e"/><path d="M27.4 112.0L35.2 116.5L35.2 107.5L27.4 103.0Z" fill="#6d4c41"/><path d="M50.8 98.5L58.6 103.0L50.8 107.5L43.0 103.0Z" fill="#8a6a5e"/><path d="M58.6 112.0L50.8 116.5L50.8 107.5L58.6 103.0Z" fill="#553a31"/><path d="M50.8 107.5L58.6 112.0L50.8 116.5L43.0 112.0Z" fill="#8a6a5e"/><path d="M43.0 121.0L50.8 125.5L50.8 116.5L43.0 112.0Z" fill="#6d4c41"/><path d="M58.6 121.0L50.8 125.5L50.8 116.5L58.6 112.0Z" fill="#553a31"/><path d="M35.2 107.5L43.0 112.0L35.2 116.5L27.4 112.0Z" fill="#8a6a5e"/><path d="M27.4 121.0L35.2 125.5L35.2 116.5L27.4 112.0Z" fill="#6d4c41"/><path d="M43.0 121.0L35.2 125.5L35.2 116.5L43.0 112.0Z" fill="#553a31"/><path d="M35.2 107.5L43.0 112.0L43.0 103.0L35.2 98.5Z" fill="#6d4c41"/><path d="M50.8 107.5L43.0 112.0L43.0 103.0L50.8 98.5Z" fill="#553a31"/><path d="M35.2 98.5L43.0 103.0L43.0 94.0L35.2 89.5Z" fill="#6d4c41"/><path d="M50.8 98.5L43.0 103.0L43.0 94.0L50.8 89.5Z" fill="#553a31"/><path d="M35.2 89.5L43.0 94.0L43.0 85.0L35.2 80.5Z" fill="#6d4c41"/><path d="M50.8 89.5L43.0 94.0L43.0 85.0L50.8 80.5Z" fill="#553a31"/><path d="M35.2 80.5L43.0 85.0L43.0 76.0L35.2 71.5Z" fill="#6d4c41"/><path d="M27.4 67.0L35.2 71.5L35.2 62.5L27.4 58.0Z" fill="#c8a27c"/><path d="M58.6 67.0L50.8 71.5L50.8 62.5L58.6 58.0Z" fill="#a8845f"/><path d="M19.6 53.5L27.4 58.0L27.4 49.0L19.6 44.5Z" fill="#c8a27c"/><path d="M66.4 53.5L58.6 58.0L58.6 49.0L66.4 44.5Z" fill="#a8845f"/><path d="M43.0 13.0L50.8 17.5L43.0 22.0L35.2 17.5Z" fill="#86d086"/><path d="M50.8 71.5L58.6 76.0L50.8 80.5L43.0 76.0Z" fill="#dcc09f"/><path d="M43.0 85.0L50.8 89.5L50.8 80.5L43.0 76.0Z" fill="#c8a27c"/><path d="M58.6 85.0L50.8 89.5L50.8 80.5L58.6 76.0Z" fill="#a8845f"/><path d="M35.2 71.5L43.0 76.0L43.0 67.0L35.2 62.5Z" fill="#6d4c41"/><path d="M50.8 71.5L43.0 76.0L43.0 67.0L50.8 62.5Z" fill="#553a31"/><path d="M19.6 17.5L27.4 22.0L19.6 26.5L11.8 22.0Z" fill="#86d086"/><path d="M11.8 31.0L19.6 35.5L19.6 26.5L11.8 22.0Z" fill="#5cb85c"/><path d="M66.4 17.5L74.1 22.0L66.4 26.5L58.6 22.0Z" fill="#86d086"/><path d="M74.1 31.0L66.4 35.5L66.4 26.5L74.1 22.0Z" fill="#46994a"/><path d="M19.6 62.5L27.4 67.0L27.4 58.0L19.6 53.5Z" fill="#5cb85c"/><path d="M66.4 62.5L58.6 67.0L58.6 58.0L66.4 53.5Z" fill="#46994a"/><path d="M11.8 49.0L19.6 53.5L19.6 44.5L11.8 40.0Z" fill="#5cb85c"/><path d="M74.1 49.0L66.4 53.5L66.4 44.5L74.1 40.0Z" fill="#46994a"/><path d="M35.2 8.5L43.0 13.0L35.2 17.5L27.4 13.0Z" fill="#86d086"/><path d="M50.8 8.5L58.6 13.0L50.8 17.5L43.0 13.0Z" fill="#86d086"/><path d="M58.6 67.0L66.4 71.5L58.6 76.0L50.8 71.5Z" fill="#dcc09f"/><path d="M50.8 80.5L58.6 85.0L58.6 76.0L50.8 71.5Z" fill="#c8a27c"/><path d="M66.4 80.5L58.6 85.0L58.6 76.0L66.4 71.5Z" fill="#a8845f"/><path d="M27.4 67.0L35.2 71.5L35.2 62.5L27.4 58.0Z" fill="#c8a27c"/><path d="M58.6 67.0L50.8 71.5L50.8 62.5L58.6 58.0Z" fill="#46994a"/><path d="M27.4 13.0L35.2 17.5L27.4 22.0L19.6 17.5Z" fill="#86d086"/><path d="M58.6 13.0L66.4 17.5L58.6 22.0L50.8 17.5Z" fill="#86d086"/><path d="M35.2 71.5L43.0 76.0L43.0 67.0L35.2 62.5Z" fill="#5cb85c"/><path d="M50.8 71.5L43.0 76.0L43.0 67.0L50.8 62.5Z" fill="#46994a"/><path d="M11.8 58.0L19.6 62.5L19.6 53.5L11.8 49.0Z" fill="#5cb85c"/><path d="M74.1 58.0L66.4 62.5L66.4 53.5L74.1 49.0Z" fill="#46994a"/><path d="M11.8 31.0L19.6 35.5L11.8 40.0L4.0 35.5Z" fill="#86d086"/><path d="M4.0 44.5L11.8 49.0L11.8 40.0L4.0 35.5Z" fill="#5cb85c"/><path d="M74.1 31.0L81.9 35.5L74.1 40.0L66.4 35.5Z" fill="#86d086"/><path d="M81.9 44.5L74.1 49.0L74.1 40.0L81.9 35.5Z" fill="#46994a"/><path d="M19.6 17.5L27.4 22.0L19.6 26.5L11.8 22.0Z" fill="#86d086"/><path d="M11.8 31.0L19.6 35.5L19.6 26.5L11.8 22.0Z" fill="#5cb85c"/><path d="M66.4 17.5L74.1 22.0L66.4 26.5L58.6 22.0Z" fill="#86d086"/><path d="M74.1 31.0L66.4 35.5L66.4 26.5L74.1 22.0Z" fill="#46994a"/><path d="M43.0 4.0L50.8 8.5L43.0 13.0L35.2 8.5Z" fill="#86d086"/><path d="M19.6 62.5L27.4 67.0L27.4 58.0L19.6 53.5Z" fill="#5cb85c"/><path d="M66.4 62.5L58.6 67.0L58.6 58.0L66.4 53.5Z" fill="#46994a"/><path d="M11.8 49.0L19.6 53.5L19.6 44.5L11.8 40.0Z" fill="#5cb85c"/><path d="M74.1 49.0L66.4 53.5L66.4 44.5L74.1 40.0Z" fill="#46994a"/><path d="M35.2 8.5L43.0 13.0L35.2 17.5L27.4 13.0Z" fill="#86d086"/><path d="M50.8 8.5L58.6 13.0L50.8 17.5L43.0 13.0Z" fill="#86d086"/><path d="M27.4 67.0L35.2 71.5L35.2 62.5L27.4 58.0Z" fill="#5cb85c"/><path d="M43.0 67.0L35.2 71.5L35.2 62.5L43.0 58.0Z" fill="#46994a"/><path d="M43.0 67.0L50.8 71.5L50.8 62.5L43.0 58.0Z" fill="#5cb85c"/><path d="M58.6 67.0L50.8 71.5L50.8 62.5L58.6 58.0Z" fill="#46994a"/><path d="M19.6 26.5L27.4 31.0L19.6 35.5L11.8 31.0Z" fill="#86d086"/><path d="M11.8 40.0L19.6 44.5L19.6 35.5L11.8 31.0Z" fill="#5cb85c"/><path d="M66.4 26.5L74.1 31.0L66.4 35.5L58.6 31.0Z" fill="#86d086"/><path d="M74.1 40.0L66.4 44.5L66.4 35.5L74.1 31.0Z" fill="#46994a"/><path d="M27.4 13.0L35.2 17.5L27.4 22.0L19.6 17.5Z" fill="#86d086"/><path d="M19.6 26.5L27.4 31.0L27.4 22.0L19.6 17.5Z" fill="#5cb85c"/><path d="M43.0 13.0L50.8 17.5L43.0 22.0L35.2 17.5Z" fill="#86d086"/><path d="M58.6 13.0L66.4 17.5L58.6 22.0L50.8 17.5Z" fill="#86d086"/><path d="M66.4 26.5L58.6 31.0L58.6 22.0L66.4 17.5Z" fill="#46994a"/><path d="M19.6 44.5L27.4 49.0L19.6 53.5L11.8 49.0Z" fill="#86d086"/><path d="M11.8 58.0L19.6 62.5L19.6 53.5L11.8 49.0Z" fill="#5cb85c"/><path d="M27.4 58.0L19.6 62.5L19.6 53.5L27.4 49.0Z" fill="#46994a"/><path d="M27.4 58.0L35.2 62.5L35.2 53.5L27.4 49.0Z" fill="#5cb85c"/><path d="M58.6 58.0L50.8 62.5L50.8 53.5L58.6 49.0Z" fill="#46994a"/><path d="M66.4 44.5L74.1 49.0L66.4 53.5L58.6 49.0Z" fill="#86d086"/><path d="M58.6 58.0L66.4 62.5L66.4 53.5L58.6 49.0Z" fill="#5cb85c"/><path d="M74.1 58.0L66.4 62.5L66.4 53.5L74.1 49.0Z" fill="#46994a"/><path d="M27.4 31.0L35.2 35.5L27.4 40.0L19.6 35.5Z" fill="#86d086"/><path d="M19.6 44.5L27.4 49.0L27.4 40.0L19.6 35.5Z" fill="#5cb85c"/><path d="M58.6 31.0L66.4 35.5L58.6 40.0L50.8 35.5Z" fill="#86d086"/><path d="M66.4 44.5L58.6 49.0L58.6 40.0L66.4 35.5Z" fill="#46994a"/><path d="M35.2 17.5L43.0 22.0L35.2 26.5L27.4 22.0Z" fill="#86d086"/><path d="M27.4 31.0L35.2 35.5L35.2 26.5L27.4 22.0Z" fill="#5cb85c"/><path d="M50.8 17.5L58.6 22.0L50.8 26.5L43.0 22.0Z" fill="#86d086"/><path d="M58.6 31.0L50.8 35.5L50.8 26.5L58.6 22.0Z" fill="#46994a"/><path d="M43.0 49.0L50.8 53.5L43.0 58.0L35.2 53.5Z" fill="#86d086"/><path d="M35.2 62.5L43.0 67.0L43.0 58.0L35.2 53.5Z" fill="#5cb85c"/><path d="M50.8 62.5L43.0 67.0L43.0 58.0L50.8 53.5Z" fill="#46994a"/><path d="M35.2 35.5L43.0 40.0L35.2 44.5L27.4 40.0Z" fill="#86d086"/><path d="M27.4 49.0L35.2 53.5L35.2 44.5L27.4 40.0Z" fill="#5cb85c"/><path d="M43.0 49.0L35.2 53.5L35.2 44.5L43.0 40.0Z" fill="#46994a"/><path d="M50.8 35.5L58.6 40.0L50.8 44.5L43.0 40.0Z" fill="#86d086"/><path d="M43.0 49.0L50.8 53.5L50.8 44.5L43.0 40.0Z" fill="#5cb85c"/><path d="M58.6 49.0L50.8 53.5L50.8 44.5L58.6 40.0Z" fill="#46994a"/><path d="M43.0 22.0L50.8 26.5L43.0 31.0L35.2 26.5Z" fill="#86d086"/><path d="M35.2 35.5L43.0 40.0L43.0 31.0L35.2 26.5Z" fill="#5cb85c"/><path d="M50.8 35.5L43.0 40.0L43.0 31.0L50.8 26.5Z" fill="#46994a"/></svg></div>
<div class="section-head"><h2 class="section-title">Train</h2><p class="section-sub">Four steps; each starts from the checkpoint the one before it saved.</p></div><ol class="steps"><li><button type="button" class="step" data-goto="specialist" data-stage="specialist"><span class="mk">1</span><strong>Specialist</strong><span>One tree type, learned from a single seed cell.</span></button></li><li><button type="button" class="step" data-goto="family" data-stage="family"><span class="mk">2</span><strong>Tree family</strong><span>Shape genes such as height and canopy spread, or all four types in one model.</span></button></li><li><button type="button" class="step" data-goto="regeneration" data-stage="regeneration"><span class="mk">3</span><strong>Regeneration</strong><span>Damage grown trees so the model learns to rebuild them.</span></button></li><li><button type="button" class="step" data-goto="environment" data-stage="environment"><span class="mk">4</span><strong>Environment</strong><span>Respond to light, water, obstacles, neighbours and wind.</span></button></li></ol>
<div class="section-head"><h2 class="section-title">Inspect</h2><p class="section-sub">Works on any run that saved a checkpoint.</p></div><ul class="steps three"><li><button type="button" class="step" data-goto="checkpoints" data-stage="inspect"><span class="mk dot" aria-hidden="true"></span><strong>View Checkpoints</strong><span>Watch a tree grow, cut it, plant seeds and edit its genes.</span></button></li><li><button type="button" class="step" data-goto="evaluation" data-stage="inspect"><span class="mk dot" aria-hidden="true"></span><strong>Stability Evaluation</strong><span>A long pass/fail test of stability and regrowth.</span></button></li><li><button type="button" class="step" data-goto="archive" data-stage="inspect"><span class="mk dot" aria-hidden="true"></span><strong>Variant Archive</strong><span>Validated genomes with previews, ready to load again.</span></button></li></ul>
<details class="more glossary"><summary>Key terms</summary><div class="more-body"><dl><dt>Checkpoint</dt><dd>Saved model weights from a run (a <code>.pt</code> file). <code>best.pt</code> is the best-scoring save; <code>latest.pt</code> is the most recent.</dd><dt>Genome</dt><dd>The inputs that pick a tree: its family, eight shape genes from −1 to 1, and a style seed for small quirks.</dd><dt>Fire rate</dt><dd>The chance that a voxel updates on a given step. Below 1, growth is slightly random, which makes the learned rule more robust.</dd><dt>IoU</dt><dd>How well the grown tree overlaps its target shape, from 0 (no overlap) to 1 (exact).</dd><dt>Curriculum</dt><dd>What a training run practises and in what order, for example basic shapes first, then gene changes.</dd><dt>Smoke preset</dt><dd>A tiny run that only checks the pipeline works. Its results are not meaningful.</dd></dl></div></details>
</section>

<section class="workspace-page" id="trainingPage" aria-labelledby="pageTitle"><div class="training-layout" id="trainingLayout">
<section class="panel" id="trainingLab" aria-labelledby="trainingTitle"><div class="panel-head"><h2 id="trainingTitle">New run</h2><span class="chip" id="kindLabel"></span></div><div class="panel-body">
<section class="cat" data-cat="what" aria-labelledby="cat-what"><h3 class="cat-label" id="cat-what"><i aria-hidden="true"></i>What to train</h3><div class="field"><div class="label-row"><label for="configSelect">Preset</label><button type="button" class="help" aria-label="About presets" aria-describedby="configSelectHint" aria-controls="configSelectHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="configSelectHint">A ready-made configuration. Full presets train a real model; smoke presets finish quickly and only check that everything runs.</span></div><select id="configSelect" aria-describedby="configSelectHint"></select></div><div class="field" id="specialistFamilyField" hidden><div class="label-row"><label for="specialistFamily">Tree type</label><button type="button" class="help" aria-label="About tree type" aria-describedby="specialistFamilyHint" aria-controls="specialistFamilyHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="specialistFamilyHint">Train one tree type on its own. Its checkpoint can then learn genes or live gene edits in step 2.</span></div><select id="specialistFamily" aria-describedby="specialistFamilyHint"><option value="branching">Branching</option><option value="conifer">Conifer</option><option value="broad_canopy">Broad canopy</option><option value="weeping">Weeping</option></select></div><div class="field" id="familyCurriculumField" hidden><div class="label-row"><label for="familyCurriculum">What to learn</label><button type="button" class="help" aria-label="About curricula" aria-describedby="familyCurriculumShort" aria-controls="familyCurriculumShort" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="familyCurriculumShort">Variation teaches genes from a fresh seed. Live transitions teach a grown tree to reshape itself when a gene or family changes. Variation and live gene transitions use matched pairs: the same family, style and growth randomness, with one gene changed, so the model learns each control’s effect.</span></div><select id="familyCurriculum" aria-describedby="familyCurriculumShort"><option value="full">Basic families + variation</option><option value="basics">Learn the basic families only</option><option value="variation">Learn variation only</option><option value="transition">Learn live family transitions</option><option value="gene_transition">Learn live gene transitions</option></select><details class="more"><summary>What this curriculum does</summary><div class="more-body"><p class="hint" id="familyCurriculumHint"></p></div></details></div><div class="field" id="geneFocusField" hidden><div class="label-row"><label for="geneFocus">Gene practice focus</label><button type="button" class="help" aria-label="About gene focus" aria-describedby="geneFocusHint" aria-controls="geneFocusHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="geneFocusHint">Extra practice at the extremes of weak genes. Every gene stays represented and the original tree is still rehearsed.</span></div><select id="geneFocus" aria-describedby="geneFocusHint"><option value="">Balanced</option><option value="height">Height</option><option value="height_branch">Height, then branch length</option><option value="custom">Custom weights in YAML</option></select></div><div class="field" id="dependencyCheckpointField" hidden><div class="label-row"><label for="dependencyCheckpoint" id="dependencyCheckpointLabel">Previous checkpoint</label><button type="button" class="help" aria-label="About the starting checkpoint" aria-describedby="dependencyCheckpointHint" aria-controls="dependencyCheckpointHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="dependencyCheckpointHint"></span></div><select id="dependencyCheckpoint" aria-describedby="dependencyCheckpointHint dependencyCheckpointMissing"></select><p class="hint error" id="dependencyCheckpointMissing" role="status" hidden></p></div></section>
<section class="cat" data-cat="run" aria-labelledby="cat-run"><h3 class="cat-label" id="cat-run"><i aria-hidden="true"></i>Run</h3><div class="field"><div class="label-row"><label for="runName">Run name <span class="opt">· optional</span></label><button type="button" class="help" aria-label="About run names" aria-describedby="runNameHint" aria-controls="runNameHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="runNameHint">Results are saved in <code>runs/&lt;name&gt;/</code>. Leave empty to generate a name.</span></div><input id="runName" maxlength="64" placeholder="Generated automatically" aria-describedby="runNameHint" autocomplete="off"></div><div class="row2"><div class="field"><div class="label-row"><label for="device">Compute device</label><button type="button" class="help" aria-label="About compute devices" aria-describedby="deviceHint" aria-controls="deviceHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="deviceHint">Auto uses a GPU when one is available.</span></div><select id="device" aria-describedby="deviceHint"><option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option><option value="mps">Apple GPU (Metal)</option></select></div><div class="field check-field"><div class="label-row"><label class="check" for="livePreview"><input id="livePreview" type="checkbox" checked aria-describedby="livePreviewHint"> Live preview</label><button type="button" class="help" aria-label="About live preview" aria-describedby="livePreviewHint" aria-controls="livePreviewHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="livePreviewHint">Shows the tree as it trains, in the job card on the right.</span></div></div></div></section>
<section class="cat" data-cat="advanced" aria-labelledby="cat-advanced"><h3 class="cat-label" id="cat-advanced"><i class="ring" aria-hidden="true"></i>Advanced</h3><details class="more" id="runOptions"><summary>Quick settings <small>iterations, world size, batch…</small></summary><div class="more-body"><div class="quick-grid" id="quickControls"></div><p class="hint">Changes are written into the YAML configuration.</p></div></details><details class="more" id="yamlOptions"><summary>Full configuration <small>YAML</small></summary><div class="more-body"><div class="label-row"><label for="editor">Configuration (YAML)</label><button type="button" class="help" aria-label="About the configuration" aria-describedby="editorHint" aria-controls="editorHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="editorHint">Every setting for this run. The choices above edit this text; anything changed here is sent as-is.</span></div><textarea id="editor" spellcheck="false" aria-describedby="editorHint"></textarea></div></details></section>
<div class="warning" id="warning" role="status" aria-live="polite"></div><div class="actions form-actions"><button type="button" class="btn primary" id="launch">Launch run</button><button type="button" class="btn ghost" id="reset">Reset to preset</button></div>
</div></section>
<section class="panel" id="runsPanel" aria-labelledby="runsTitle"><div class="panel-head"><div class="title-row"><h2 id="runsTitle">Runs</h2><button type="button" class="help" aria-label="About the run list" aria-describedby="runsHint" aria-controls="runsHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="runsHint">Jobs in progress come first. Select a run to see its images, metrics and log below. ⋯ shows its settings and the delete action.</span></div><button type="button" class="btn small ghost" id="refresh">Refresh</button></div><div class="run-tools"><label class="sr-only" for="search">Filter runs</label><input id="search" type="search" placeholder="Filter by name" autocomplete="off"></div><div class="run-list" id="runList"><div class="empty">Loading runs…</div></div></section>
<section class="panel results" id="resultsPanel" aria-labelledby="resultTitle"><div class="panel-head result-head"><div class="title-row"><h2 id="resultTitle">Select a run</h2><span id="resultKind"></span></div><span class="quiet" id="resultDate"></span></div><div class="panel-body" id="resultBody"><div class="empty">Select a run to see its images, metrics and training log.</div></div></section>
</div></section>

<section class="workspace-page" id="evaluationPage" aria-labelledby="pageTitle"><section class="panel" id="stabilityEvaluation" aria-labelledby="evaluationTitle"><div class="panel-head"><div class="title-row"><h2 id="evaluationTitle">Test a checkpoint</h2><button type="button" class="help" aria-label="About what counts as a pass" aria-describedby="evaluationPassHint" aria-controls="evaluationPassHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationPassHint">To pass, every case must stay finite and bounded, stay connected, stay close to its target, stop drifting, and regrow after damage. Damage cycles through sphere, cuboid, top-cut and random-dropout patterns.</span></div><span class="badge" id="evaluationStatus" role="status" aria-live="polite">Ready</span></div><div class="panel-body">
<section class="cat" data-cat="open" aria-labelledby="cat-eval-open"><h3 class="cat-label" id="cat-eval-open"><i aria-hidden="true"></i>Checkpoint</h3><div class="row2"><div class="field"><label for="evaluationRun">Run</label><select id="evaluationRun"></select></div><div class="field"><div class="label-row"><label for="evaluationCheckpoint">Checkpoint</label><button type="button" class="help" aria-label="About checkpoint files" aria-describedby="evaluationCheckpointHint" aria-controls="evaluationCheckpointHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationCheckpointHint"><code>best.pt</code> is the best-scoring save; <code>latest.pt</code> is the most recent.</span></div><select id="evaluationCheckpoint" aria-describedby="evaluationCheckpointHint"></select></div></div></section><section class="cat" data-cat="advanced" aria-labelledby="cat-eval-advanced"><h3 class="cat-label" id="cat-eval-advanced"><i class="ring" aria-hidden="true"></i>Advanced</h3><details class="more"><summary>Test settings <small>scope, length, damage seeds, device</small></summary><div class="more-body"><div class="evaluation-controls"><div class="field"><div class="label-row"><label for="evaluationScope">Evaluation scope</label><button type="button" class="help" aria-label="About evaluation scope" aria-describedby="evaluationScopeHint" aria-controls="evaluationScopeHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationScopeHint">The run’s own tree, or a panel of many genomes (gene models only; can take several minutes).</span></div><select id="evaluationScope" aria-describedby="evaluationScopeHint"><option value="specimen">Default specimen</option><option value="family">Full genome family panel</option></select></div><div class="field"><div class="label-row"><label for="evaluationHorizons">Undamaged horizons</label><button type="button" class="help" aria-label="About horizons" aria-describedby="evaluationHorizonsHint" aria-controls="evaluationHorizonsHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationHorizonsHint">How long each tree grows before it is measured and damaged.</span></div><select id="evaluationHorizons" aria-describedby="evaluationHorizonsHint"><option value="1024,2048">1,024 and 2,048 steps</option><option value="1024">1,024 steps</option><option value="2048">2,048 steps</option></select></div><div class="field"><div class="label-row"><label for="evaluationRecovery">Recovery after damage</label><button type="button" class="help" aria-label="About recovery" aria-describedby="evaluationRecoveryHint" aria-controls="evaluationRecoveryHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationRecoveryHint">Steps the tree gets to regrow after it is damaged.</span></div><select id="evaluationRecovery" aria-describedby="evaluationRecoveryHint"><option value="256">256 steps</option><option value="128">128 steps</option><option value="512">512 steps</option></select></div><div class="field"><div class="label-row"><label for="evaluationSeeds">Fire-mask / damage seeds</label><button type="button" class="help" aria-label="About seeds" aria-describedby="evaluationSeedsHint" aria-controls="evaluationSeedsHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="evaluationSeedsHint">1 to 8 whole numbers, comma-separated. Each seed changes which voxels update and which damage is applied.</span></div><input id="evaluationSeeds" value="1001, 1002, 1003, 1004" aria-describedby="evaluationSeedsHint"></div><div class="field"><label for="evaluationDevice">Compute device</label><select id="evaluationDevice"><option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option><option value="mps">Apple GPU (Metal)</option></select></div></div></div></details></section><div class="actions form-actions"><button type="button" class="btn primary" id="evaluationRunButton">Evaluate checkpoint</button></div>
<div id="evaluationResults"><div class="empty">Choose a checkpoint, then press Evaluate checkpoint.</div></div>
</div></section></section>

<section class="workspace-page" id="checkpointPage" aria-labelledby="pageTitle"><div class="lab-layout" id="designLab">
<section class="panel lab-controls" aria-labelledby="labTitle"><div class="viewer-head"><h2 id="labTitle">Checkpoint viewer</h2><span class="badge" id="labStatus" role="status" aria-live="polite">No checkpoint</span></div>
<section class="cat" data-cat="open" aria-labelledby="groupOpen"><h3 class="cat-label" id="groupOpen"><i aria-hidden="true"></i>Open</h3><div class="field"><div class="label-row"><label for="labRun">Run</label><button type="button" class="help" aria-label="About the run list" aria-describedby="labRunHint" aria-controls="labRunHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labRunHint">Only runs that saved a checkpoint are listed.</span></div><select id="labRun" aria-describedby="labRunHint"></select></div><div class="field"><label for="labCheckpoint">Checkpoint file</label><select id="labCheckpoint"></select></div><div class="actions"><button type="button" class="btn primary" id="labLoad">Open checkpoint</button></div><div class="model-summary" id="labModelSummary"><span>Model</span><b>Open a checkpoint</b></div><details class="more"><summary>Advanced</summary><div class="more-body"><div class="field"><div class="label-row"><label for="labDevice">Compute device</label><button type="button" class="help" aria-label="About the viewer device" aria-describedby="labDeviceHint" aria-controls="labDeviceHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labDeviceHint">Used the next time you press Open checkpoint.</span></div><select id="labDevice" aria-describedby="labDeviceHint"><option value="auto">Auto</option><option value="cpu">CPU</option><option value="cuda">CUDA GPU</option><option value="mps">Apple GPU (Metal)</option></select></div><button type="button" class="btn small danger" id="labDeleteCheckpoint">Delete this checkpoint file…</button></div></details></section>
<section class="cat" data-cat="grow" aria-labelledby="groupGrow"><h3 class="cat-label" id="groupGrow"><i aria-hidden="true"></i>Grow</h3><div class="lab-toolbar"><button type="button" class="btn primary" id="labPlay" disabled>Play</button><button type="button" class="btn" id="labStep" disabled>Step</button><button type="button" class="btn" id="labReset" disabled title="Restart from a single seed cell">Reset seed</button></div><div class="lab-stats" id="labStats" aria-live="off"><div class="lab-stat"><b>—</b><small>step</small></div><div class="lab-stat"><b>—</b><small>device steps/s</small></div><div class="lab-stat"><b>—</b><small>cells</small></div><div class="lab-stat"><b>—</b><small>device</small></div></div><details class="more"><summary>Playback</summary><div class="more-body"><div class="field slider"><div class="slider-head"><div class="label-row"><label for="labSpeed">Playback speed</label><button type="button" class="help" aria-label="About playback speed" aria-describedby="labSpeedHint" aria-controls="labSpeedHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labSpeedHint">1× uses one-fifth of measured device throughput; 5× removes the throttle.</span></div><output id="labSpeedValue" for="labSpeed">1× · measuring</output></div><input id="labSpeed" type="range" min="0" max="10" step="1" value="6" aria-describedby="labSpeedHint"></div><div class="label-row"><button type="button" class="btn small danger" id="labClear" disabled aria-describedby="labClearHint">Clear world</button><button type="button" class="help" aria-label="About Clear world" aria-describedby="labClearHint" aria-controls="labClearHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labClearHint">Removes every cell. Plant a new seed by double-clicking a slice view.</span></div></div></details></section>
<section class="cat" data-cat="edit" aria-labelledby="groupEdit"><h3 class="cat-label" id="groupEdit"><i aria-hidden="true"></i>Edit</h3><div class="lab-hidden" id="lab3dControls"><div class="field"><div class="label-row"><label for="labView">View</label><button type="button" class="help" aria-label="About views" aria-describedby="labViewHint" aria-controls="labViewHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labViewHint">3D shows the whole tree. Slice and projection views edit one layer at a time.</span></div><select id="labView" aria-describedby="labViewHint"><option value="voxels">3D voxels</option><option value="slice">Z slice</option><option value="top">Top projection</option><option value="front">Front projection</option><option value="side">Side projection</option></select></div><div class="field slider"><div class="slider-head"><label for="labLayer">Editing layer</label><output id="labLayerValue" for="labLayer">0</output></div><input id="labLayer" type="range" min="0" max="0" value="0"></div></div><div class="field"><label for="labTool">Mouse tool</label><select id="labTool" aria-describedby="labToolHint"><option value="rotate">Rotate view</option><option value="erase">Damage / erase</option><option value="seed">Seed</option></select><p class="hint" id="labToolHint">Drag to rotate, scroll to zoom. Choose Damage / erase to cut the tree.</p></div><details class="more"><summary>Tool options</summary><div class="more-body"><div class="field slider"><div class="slider-head"><div class="label-row"><label for="labRadius">Eraser radius</label><button type="button" class="help" aria-label="About eraser radius" aria-describedby="labRadiusHint" aria-controls="labRadiusHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labRadiusHint">Size of the damage, in cells.</span></div><output id="labRadiusValue" for="labRadius">2</output></div><input id="labRadius" type="range" min="1" max="12" value="2" aria-describedby="labRadiusHint"></div></div></details><div class="utility-launchers"><button type="button" class="btn" id="openTreeGenomeWindow" disabled>Edit genes ↗</button><button type="button" class="btn" id="openEnvironmentWindow" disabled>Edit environment ↗</button><button type="button" class="help" aria-label="About the gene and environment editors" aria-describedby="labUtilityHint" aria-controls="labUtilityHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labUtilityHint">Opens Tree Genome Lab or Environment Lab in a separate window, connected to the checkpoint open here.</span></div></section>
</section>
<div class="lab-stage"><div class="lab-canvas-wrap"><canvas id="labCanvas" width="32" height="32" tabindex="0" aria-label="Interactive neural cellular automaton world. In 3D view, drag or use arrow keys to rotate and plus or minus to zoom."></canvas><div class="lab-empty" id="labEmpty"><b>No checkpoint open</b><span>Pick a run and press Open checkpoint.</span></div></div><aside class="target-preview" aria-label="Training target"><div class="target-preview-head"><div class="label-row"><span>Training target</span><button type="button" class="help" aria-label="About the training target" aria-describedby="labTargetHint" aria-controls="labTargetHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="labTargetHint">The shape this model was trained to grow. Always shown for comparison · 3D targets use voxels.</span></div><b id="labTargetCaption">Loads with checkpoint</b></div><div class="target-frame"><canvas id="labTargetCanvas" width="32" height="32" aria-label="Training target preview"></canvas><div class="lab-empty" id="labTargetEmpty"><span>Target</span></div></div></aside><p class="lab-help">Double-click to place a seed. Choose Damage / erase, then click or drag to remove every channel in that region. For 3D projections, edits occur on the selected layer.</p></div>
</div></section>

<section class="workspace-page" id="archivePage" aria-labelledby="pageTitle"><section class="panel" id="variantArchive" aria-labelledby="archiveTitle"><div class="panel-head"><h2 id="archiveTitle">Saved variants</h2><span class="badge" id="archiveCount">0 variants</span></div><div class="panel-body">
<div class="archive-filters"><div class="field"><label for="archiveFamily">Family</label><select id="archiveFamily"><option value="">All families</option></select></div><div class="field"><label for="archiveMethod">Creation method</label><select id="archiveMethod"><option value="">All methods</option><option value="manual">Manual</option><option value="random">Random</option><option value="mutation">Mutation</option><option value="interpolation">Interpolation</option></select></div><button type="button" class="btn" id="archiveRefresh">Refresh archive</button></div>
<details class="more"><summary>More filters</summary><div class="more-body"><div class="archive-filters"><div class="field"><label for="archiveModelKind">Model kind</label><select id="archiveModelKind"><option value="">All models</option><option value="tree_family">Tree family</option><option value="tree_specialist">Tree specialist</option><option value="tree_gene">Specialist gene model</option></select></div><div class="field"><div class="label-row"><label for="archiveMinScore">Minimum persistence score</label><button type="button" class="help" aria-label="About persistence scores" aria-describedby="archiveMinScoreHint" aria-controls="archiveMinScoreHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="archiveMinScoreHint">From 0 to 1. Higher means the tree held its shape better.</span></div><input id="archiveMinScore" type="number" min="0" max="1" step="0.01" placeholder="Any" aria-describedby="archiveMinScoreHint"></div></div></div></details>
<div class="archive-grid" id="archiveList" aria-live="polite"><div class="empty">No variants yet. Validate a genome in Tree Genome Lab and save it to see it here.</div></div>
</div></section></section>

<section class="workspace-page" id="utilityPage"><div class="utility-head"><div><p class="eyebrow">Checkpoint utility</p><h2 id="utilityTitle">Lab</h2><p id="utilityDescription"></p></div><button type="button" class="btn" id="utilityClose">Close window</button></div><div class="panel utility-panel"><div id="utilityContent"></div></div></section>
<div id="utilityParking" hidden>
<details class="lab-section lab-hidden" id="treeGenomePanel" open><summary>Tree Genome Lab</summary><div class="lab-section-body">
<div class="lab-note active" id="treeGenomeStatus" role="status" aria-live="polite">Genome controls load with an all-family or single-tree gene checkpoint.</div>
<div class="compact-grid"><div class="field"><div class="label-row"><label for="treeFamily">Tree family</label><button type="button" class="help" aria-label="About tree families" aria-describedby="treeFamilyHint" aria-controls="treeFamilyHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeFamilyHint">Each family is a separate shape; families can’t be blended.</span></div><select id="treeFamily" aria-describedby="treeFamilyHint"></select></div><div class="field"><div class="label-row"><label for="treeStyleSeed">Style seed</label><button type="button" class="help" aria-label="About style seeds" aria-describedby="treeStyleSeedHint" aria-controls="treeStyleSeedHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeStyleSeedHint">Gives each tree its own small quirks.</span></div><input id="treeStyleSeed" type="number" min="0" max="2147483647" step="1" aria-describedby="treeStyleSeedHint"></div></div>
<div class="gene-head"><div class="label-row"><span class="field-label">Shape genes</span><button type="button" class="help" aria-label="About shape genes" aria-describedby="treeGenesHint" aria-controls="treeGenesHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeGenesHint">−1 to 1 · 0 is the family default · lock a gene to keep it when randomizing.</span></div></div>
<div class="gene-grid" id="treeGeneControls"></div>
<div class="label-row"><label class="check" for="treeLiveRemodel"><input id="treeLiveRemodel" type="checkbox" aria-describedby="treeLiveRemodelHint"> Live remodel: change the grown tree in place</label><button type="button" class="help" aria-label="About live remodel" aria-describedby="treeLiveRemodelHint" aria-controls="treeLiveRemodelHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeLiveRemodelHint">Off by default: Apply genome stages it for the next Reset seed or placed seed. On: the grown tree reshapes now. For learned remodeling, train with live family transitions (family changes) or live gene transitions (shape sliders).</span></div>
<div class="sub-actions"><button type="button" class="btn primary" id="treeApply">Apply genome</button><button type="button" class="btn" id="treeRandomize">Randomize</button></div>
<details class="more"><summary>Mutate <small>small random changes</small></summary><div class="more-body"><div class="compact-grid"><div class="field slider"><div class="slider-head"><label for="treeMutation">Mutation strength</label><output id="treeMutationValue" for="treeMutation">0.15</output></div><input id="treeMutation" type="range" min="0" max="1" step="0.01" value="0.15"></div><div class="field"><div class="label-row"><label for="treeOperationSeed">Operation seed</label><button type="button" class="help" aria-label="About operation seeds" aria-describedby="treeOperationSeedHint" aria-controls="treeOperationSeedHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeOperationSeedHint">Same seed, same result. Also used by Randomize.</span></div><input id="treeOperationSeed" type="number" min="0" max="2147483647" step="1" value="42" aria-describedby="treeOperationSeedHint"></div></div><button type="button" class="btn" id="treeMutate">Mutate unlocked genes</button></div></details>
<details class="more"><summary>Blend two genomes <small>A → B</small></summary><div class="more-body"><div class="sub-actions"><button type="button" class="btn" id="treeStoreA" aria-describedby="treeBlendHint">Store A</button><button type="button" class="btn" id="treeStoreB">Store B</button><button type="button" class="help" aria-label="About blending" aria-describedby="treeBlendHint" aria-controls="treeBlendHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeBlendHint">Store two genomes of the same family, then stage a point between them.</span></div><div class="slot-state" id="treeSlotState" aria-live="polite">A: empty · B: empty</div><div class="field slider"><div class="slider-head"><label for="treeInterpolation">A → B interpolation</label><output id="treeInterpolationValue" for="treeInterpolation">0.50</output></div><input id="treeInterpolation" type="range" min="0" max="1" step="0.01" value="0.5"></div><button type="button" class="btn" id="treeInterpolate" disabled>Stage interpolation</button></div></details>
<details class="more"><summary>Validate and save to archive</summary><div class="more-body"><div class="compact-grid"><div class="field"><label for="treeValidationSteps">Validation steps</label><input id="treeValidationSteps" type="number" min="1" max="2048" step="1" value="512"></div><div class="field"><label for="treeRecoverySteps">Recovery steps</label><input id="treeRecoverySteps" type="number" min="1" max="1024" step="1" value="128"></div></div><div class="field"><label for="treeFireSeeds">Fire-mask seeds (1–8, comma-separated)</label><input id="treeFireSeeds" value="1001, 1002"></div><div class="sub-actions"><button type="button" class="btn primary" id="treeValidate" aria-describedby="treeValidateHint">Validate candidate</button><button type="button" class="help" aria-label="About validation" aria-describedby="treeValidateHint" aria-controls="treeValidateHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeValidateHint">Validation grows this exact genome, damages it, and checks that it persists and regrows. Only accepted candidates can be archived.</span></div><div class="lab-note" id="treeValidationStatus" role="status" aria-live="polite">Validation has not run for this candidate.</div><div class="lab-stats" id="treeMorphologyStats"><div class="lab-stat"><b>—</b><small>persistence</small></div><div class="lab-stat"><b>—</b><small>height</small></div><div class="lab-stat"><b>—</b><small>canopy spread</small></div><div class="lab-stat"><b>—</b><small>occupied volume</small></div></div><div class="compact-grid"><div class="field"><label for="archiveCreationMethod">Archive creation method</label><select id="archiveCreationMethod"><option value="manual">Manual</option><option value="random">Random</option><option value="mutation">Mutation</option><option value="interpolation">Interpolation</option></select></div><div class="field"><label for="archiveParents">Parent variant ids (comma-separated)</label><input id="archiveParents" placeholder="Optional except mutation/interpolation"></div></div><button type="button" class="btn" id="treeArchive" disabled title="Validate this exact candidate first">Save to archive</button></div></details>
<details class="more"><summary>Import or export JSON</summary><div class="more-body"><div class="sub-actions"><button type="button" class="btn" id="treeDownload">Download JSON</button><button type="button" class="btn" id="treeLoad" aria-describedby="treeLoadHint">Load JSON</button><button type="button" class="help" aria-label="About loading JSON" aria-describedby="treeLoadHint" aria-controls="treeLoadHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="treeLoadHint">Loading fills in the controls; press Apply genome to use it.</span><input class="json-file" id="treeJsonFile" type="file" accept="application/json,.json" tabindex="-1" aria-hidden="true"></div></div></details>
</div></details>
<details class="lab-section lab-hidden" id="environmentPanel"><summary>Environment Lab</summary><div class="lab-section-body">
<div class="gene-head"><div class="label-row"><span class="field-label">Conditions</span><button type="button" class="help" aria-label="About environment conditions" aria-describedby="environmentHint" aria-controls="environmentHint" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="environmentHint">Changing conditions sensed by cells, not inherited genome values. Press Apply environment to update the local fields.</span></div></div>
<div class="environment-grid" id="environmentControls"></div>
<div class="sub-actions"><button type="button" class="btn primary" id="environmentApply">Apply environment</button><button type="button" class="btn" id="environmentReset">Restore loaded values</button></div>
</div></details>
</div>
</div></main></div><div class="toast" role="status" aria-live="polite" id="toast"></div><script>
let TOKEN='__TOKEN__';let state={configs:[],runs:[],jobs:[],lab:null},kind='all',selectedRun=null,lab=null,labPlaying=false,labBusy=false,labLoading=false,labEditing=false,labMoved=false,labPlayGeneration=0,labLoopTimer=null,labDeviceRate=0,labClickTimer=null,labVoxelData=null,labTargetVoxelData=null,labTargetKey='',labYaw=-.7,labPitch=.55,labZoom=1,labOrbiting=false,labLastX=0,labLastY=0,labPickFaces=[],treeSchema=null,treeDraft=null,treeDirty=false,treeSlotA=null,treeSlotB=null,treeSlotAParent=null,treeSlotBParent=null,environmentDraft=null,environmentDirty=false,labValidating=false,archiveItems=[],loadedVariantId=null;const $=s=>document.querySelector(s),esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(url,options={},retry=true){const r=await fetch(url,options),data=await r.json();if(retry&&r.status===403&&data.token&&options.body){TOKEN=data.token;const body=JSON.parse(options.body);body.token=TOKEN;return api(url,{...options,body:JSON.stringify(body)},false)}if(!r.ok)throw new Error(data.error||r.statusText);return data}function toast(message,error=false){const t=$('#toast');t.textContent=message;t.className='toast'+(error?' error':'');t.style.display='block';setTimeout(()=>t.style.display='none',3200)}
const stagePages={specialist:{kind:'specialist',number:'01',title:'Specialist',description:'Train one tree type from a single seed cell.',detail:'Train one tree type (branching, conifer, broad canopy or weeping) from a single seed cell. Its checkpoint is the starting point for step 2.'},family:{kind:'family',number:'02',title:'Tree family',description:'Teach a model the shape genes, or all four tree types at once.',detail:'Teach a trained model the shape genes, or train all four tree types in one model. Choose what to learn and which checkpoint to start from.'},regeneration:{kind:'regeneration',number:'03',title:'Regeneration',description:'Train a family model to rebuild its shape after damage.',detail:'Keep training a tree-family checkpoint while damaging grown trees, so the model learns to rebuild its own shape.'},environment:{kind:'environment',number:'04',title:'Environment',description:'Train the regenerating model to adapt to light, water, obstacles and wind.',detail:'Keep training the regeneration checkpoint under changing light, water, obstacles, crowding, gravity and wind.'},pipeline:{kind:'experiments',number:'—',title:'Full pipeline',description:'Run all four steps in order with one launch.',detail:'Each step starts from the checkpoint the previous one saved, so the whole chain runs unattended.'}};
const pageInfo={overview:{eyebrow:'Start here',title:'Overview',lead:'Grow 3D trees from a single cell, then watch, damage and test them.'},evaluation:{eyebrow:'Inspect',title:'Stability Evaluation',lead:'Grow a checkpoint far past training, damage it, and get a pass or fail.',detail:'Grows a checkpoint far past its training length, damages it, and checks that it stays stable and regrows.'},checkpoints:{eyebrow:'Inspect',title:'View Checkpoints',lead:'Open a checkpoint, watch it grow, then cut it or edit its genes.',detail:'Compare the grown tree with its training target, damage it, plant seeds, or open the gene and environment editors.'},archive:{eyebrow:'Inspect',title:'Variant Archive',lead:'Genomes that passed validation, ready to load again.',detail:'Each variant shows its target and grown previews. Load one into the open checkpoint to keep exploring it.'}};
const stageNames={specialist:'Specialist',family:'Tree family',regeneration:'Regeneration',environment:'Environment',experiments:'Other'};
function stageTag(kind,label=''){return`<span class="chip" data-stage="${esc(kind)}">${esc(label||stageNames[kind]||String(kind||'run').replaceAll('_',' '))}</span>`}
function setMenu(open){const side=$('.side'),toggle=$('#menuToggle');if(!side||!toggle)return;side.classList.toggle('menu-open',open);toggle.setAttribute('aria-expanded',String(open));toggle.textContent=open?'Close':'Menu'}
function setupWorkspace(){$('#utilityClose').onclick=()=>window.close();const requested=new URLSearchParams(location.search).get('page')||'overview';showPage(requested)}
function showPage(page){closeTip();const utility=page==='genome'||page==='environment-lab',definition=stagePages[page];document.body.classList.toggle('utility-window',utility);document.querySelectorAll('.workspace-page').forEach(section=>section.classList.remove('active'));if(utility){const genome=page==='genome',panel=$(genome?'#treeGenomePanel':'#environmentPanel');$('#utilityTitle').textContent=genome?'Tree Genome Lab':'Environment Lab';$('#utilityDescription').textContent=genome?'Edit inherited genes, randomize, mutate, interpolate, validate, and archive the loaded tree-family checkpoint.':'Edit changing local conditions sensed by the currently loaded checkpoint.';$('#utilityContent').append(panel);panel.open=true;panel.classList.remove('lab-hidden');$('#utilityPage').classList.add('active');document.title=`${$('#utilityTitle').textContent} · MorphoVoxel`;return}let info;if(definition){kind=definition.kind;$('#trainingPage').classList.add('active');info={eyebrow:definition.number==='—'?'Train · all steps':`Train · step ${Number(definition.number)} of 4`,title:definition.title,lead:definition.description,detail:definition.detail};configs(true);runs()}else if(page==='evaluation'){$('#evaluationPage').classList.add('active');syncEvaluationRuns()}else if(page==='checkpoints'){$('#checkpointPage').classList.add('active')}else if(page==='archive'){$('#archivePage').classList.add('active');refreshVariantArchive()}else{page='overview';$('#overviewPage').classList.add('active')}info=info||pageInfo[page];$('#pageEyebrow').textContent=info.eyebrow;$('#pageTitle').textContent=info.title;$('#pageLead').textContent=info.lead;$('#pageHelp').textContent=info.detail||'';$('#pageHelpButton').hidden=!info.detail;document.body.dataset.stage=definition?definition.kind:page==='overview'?'overview':'inspect';document.title=`${info.title} · MorphoVoxel`;document.querySelectorAll('.nav button[data-page]').forEach(button=>{const current=button.dataset.page===page;button.classList.toggle('active',current);if(current)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current')});setMenu(false);const url=new URL(location.href);url.searchParams.set('page',page);history.replaceState(null,'',url)}
function openUtilityWindow(page){if(!lab){toast('Open a checkpoint first',true);return}const popup=window.open(`/?page=${page}`,`morphovoxel-${page}-lab`,'popup=yes,width=700,height=920,resizable=yes,scrollbars=yes');if(!popup)toast('Allow pop-up windows for this local dashboard',true)}
function matchesArea(item){if(kind==='all')return true;const pipelineConfigs={specialist:['tree_specialist.yaml','smoke_tree_specialist.yaml'],family:['tree_family.yaml','tree_family_finetune.yaml','smoke_tree_family.yaml'],regeneration:['tree_regeneration.yaml','smoke_tree_regeneration.yaml'],environment:['tree_environment.yaml','smoke_tree_environment.yaml']};return Object.hasOwn(item,'content')&&pipelineConfigs[kind]?pipelineConfigs[kind].includes(item.name):item.kind===kind}
function configs(force=false){const select=$('#configSelect'),previous=select.value,items=state.configs.filter(matchesArea);select.innerHTML=items.map(c=>`<option value="${esc(c.name)}">${esc(c.title)} · ${esc(c.subtitle)}</option>`).join('');if(items.some(c=>c.name===previous))select.value=previous;if(force||$('#editor').dataset.config!==select.value)loadConfig()}
const specialistGenomePattern=/^tree_genome:[^\n]*(?:\n[ \t]+[^\n]*)*/m;
function specialistFamilyValue(){const block=$('#editor').value.match(specialistGenomePattern)?.[0]||'';return block.match(/\bfamily:[ \t]*['"]?([a-z_]+)/)?.[1]||'branching'}
function setSpecialistFamily(value){
  if(!['branching','conifer','broad_canopy','weeping'].includes(value))throw new Error('Choose a valid tree type');
  const editor=$('#editor'),match=editor.value.match(specialistGenomePattern);
  let block=match?.[0]||'tree_genome:';
  if(/\bfamily:/.test(block))block=block.replace(/\bfamily:[ \t]*['"]?[a-z_]+['"]?/,`family: ${value}`);
  else if(/^tree_genome:[ \t]*\{/.test(block))block=block.replace('{',`{family: ${value}${/\{\s*\}/.test(block)?'':', '}`);
  else block=block.replace(/^tree_genome:[^\n]*/,line=>`${line}\n  family: ${value}`);
  editor.value=match?editor.value.replace(specialistGenomePattern,()=>block):editor.value+`\n${block}\n`;
}
function syncSpecialistFamily(){const field=$('#specialistFamilyField');field.hidden=!['tree_specialist.yaml','smoke_tree_specialist.yaml'].includes($('#configSelect').value);if(!field.hidden)$('#specialistFamily').value=specialistFamilyValue()}
function setGeneFocus(value){
  if(value==='custom')return;
  const weights={height:'{height: 4}',height_branch:'{height: 4, branch_length: 2}'};
  const block=`gene_focus_weights: ${weights[value]||'{}'}`;
  const pattern=/^gene_focus_weights:[^\n]*(?:\n[ \t]+[^\n]*)*/m;
  const editor=$('#editor');editor.value=pattern.test(editor.value)?editor.value.replace(pattern,()=>block):editor.value+`\n${block}\n`;
}
function syncFamilyCurriculum(){
  $('#geneFocusField').hidden=true;
  const field=$('#familyCurriculumField');field.hidden=!['tree_family.yaml','tree_family_finetune.yaml'].includes($('#configSelect').value);if(field.hidden)return;
  const mode=yamlText('family_curriculum')||'full';
  $('#geneFocusField').hidden=$('#configSelect').value!=='tree_family_finetune.yaml'||!['variation','gene_transition'].includes(mode);
  const block=$('#editor').value.match(/^gene_focus_weights:[^\n]*(?:\n[ \t]+[^\n]*)*/m)?.[0]||'';
  const weights=Object.fromEntries([...block.matchAll(/([a-z_]+):\s*(\d+)/g)].map(match=>[match[1],Number(match[2])]));
  $('#geneFocus').value=!Object.keys(weights).length?'':Object.keys(weights).length===1&&weights.height===4?'height':Object.keys(weights).length===2&&weights.height===4&&weights.branch_length===2?'height_branch':'custom';
  const percent=Math.round((yamlNumber('basic_family_fraction')??.25)*100);
  const descriptions={full:`Use the first ${percent}% of updates for basic families, validate them, then train variation for the remaining updates. Variation rehearses the bases just learned in one of every four batches. With validation enabled, best checkpoints must retain their base quality.`,basics:'Train all four families with neutral genes, a fixed environment, and a small set of style seeds. Validate each family’s shape and stability. Use the resulting checkpoint in variation training later.',variation:'Train single-gene changes, gradually add combinations and more styles, and rehearse the original base in one of every four batches, alongside neutral examples. A specialist’s exact original genes and style are preserved. With validation enabled, best checkpoints must retain original base quality. All model weights remain trainable.',transition:'Grow a source tree, keep its complete voxel state, switch its family, and train toward the new shape. About 50% of batches practice switches, 25% rehearse base trees, and 25% rehearse previously learned variation. With validation enabled, best checkpoints must also retain original growth quality. Genes stay neutral, styles and environment stay fixed within each switch. Validation tests all 12 directions. Start from a checkpoint that already grows the basic families.',gene_transition:'Grow a tree, keep its complete voxel state, change one gene such as height or canopy spread, and train it to remodel in both directions. Start with small edits, then widen the range and vary other genes and styles. About 25% of batches practice edits, 25% continue growing edited states, 25% rehearse base trees, and 25% rehearse learned variation. Edit pairs always change a gene; half connect the original base to an edited value so return-to-base is practiced too. With validation enabled, best checkpoints must retain original growth and pass long repeated-edit checks. Family, style, and environment stay fixed within each edit. Validation checks all eight shape genes and the voxels that should change. Start from a checkpoint already trained on variation.'};
  $('#familyCurriculum').value=mode;
  const source=state.runs.find(run=>yamlText('initialize_from_checkpoint').startsWith(`runs/${run.name}/checkpoints/`));
  const scope=['variation','gene_transition'].includes(mode)?(source?.model_kind==='tree_family'?'This checkpoint trains all four families and keeps family controls. ':source?'Only this specialist’s tree type is trained; its family stays fixed. ':'Specialist checkpoints train only their tree type; family checkpoints train all four. '):'';
  const fineTune=$('#configSelect').value==='tree_family_finetune.yaml'?`Fine-tuning uses a fresh optimizer at learning rate ${yamlNumber('learning_rate')} and starts at gene span ${yamlNumber('initial_genome_span')}. `:'';
  $('#familyCurriculumHint').textContent=fineTune+scope+(descriptions[mode]||'Choose a valid curriculum.');
}
const dependencySpecs={
'tree_family.yaml':{key:'initialize_from_checkpoint',kinds:['specialist','family','regeneration','environment'],models:['tree_specialist','tree_family','tree_gene'],label:'Start from checkpoint',hint:'Variation and live gene transitions inherit the selected checkpoint’s architecture and tree-type scope. Each curriculum starts a fresh optimizer, training pool, and schedule.'},
'tree_regeneration.yaml':{key:'resume',kinds:['family'],model:'tree_family',context:12,label:'Resume tree-family checkpoint',hint:'Choose the family model that should learn persistence and damage recovery.'},
'tree_environment.yaml':{key:'resume',kinds:['regeneration'],model:'tree_family',context:12,label:'Resume regeneration checkpoint',hint:'Choose the damage-trained family that should learn environmental adaptation.'}};
dependencySpecs['tree_family_finetune.yaml']=dependencySpecs['tree_family.yaml'];
function yamlText(key){const match=$('#editor').value.match(new RegExp(`^${key}:\\s*([^#\\n]+)`,'m'));return match?match[1].trim():''}
function setYamlText(key,value){const editor=$('#editor'),pattern=new RegExp(`^${key}:\\s*[^#\\n]*(\\s*(?:#.*)?)$`,'m');editor.value=pattern.test(editor.value)?editor.value.replace(pattern,`${key}: ${value}$1`):editor.value+(`${editor.value.endsWith('\n')?'':'\n'}${key}: ${value}\n`)}
function setDependencyCheckpoint(value){const key=dependencySpecs[$('#configSelect').value].key;if(key==='initialize_from_checkpoint')$('#editor').value=$('#editor').value.replace(/^(?:resume|initialize_from_specialist):[^\n]*\n?/gm,'');setYamlText(key,value);syncFamilyCurriculum()}
function syncDependencyCheckpoints(){syncSpecialistFamily();syncFamilyCurriculum();const spec=kind==='specialist'?null:dependencySpecs[$('#configSelect').value],field=$('#dependencyCheckpointField'),select=$('#dependencyCheckpoint');field.hidden=!spec;if(!spec)return;$('#dependencyCheckpointLabel').textContent=spec.label;const genes=['variation','gene_transition'].includes(yamlText('family_curriculum'));const candidates=state.runs.filter(run=>run.tree_schema_compatible!==false&&(spec.models?spec.models.includes(run.model_kind)&&(run.model_kind!=='tree_gene'||genes)&&(genes?true:run.model_kind==='tree_specialist'?Number(run.context_channels)<=(yamlText('environment_conditioning')==='false'?0:12):Number(run.context_channels)===(yamlText('environment_conditioning')==='false'?0:12)):spec.kinds.includes(run.kind)&&run.model_kind===spec.model&&Number(run.context_channels)===spec.context)).flatMap(run=>run.checkpoints.map(checkpoint=>({path:`runs/${run.name}/checkpoints/${checkpoint}`,label:`${run.name} · ${run.settings?.tree_genome?.family||run.model_kind} · ${checkpoint}`})));const current=yamlText(spec.key);select.innerHTML=candidates.length?candidates.map(item=>`<option value="${esc(item.path)}">${esc(item.label)}</option>`).join(''):'<option value="">No compatible checkpoints found</option>';const chosen=candidates.some(item=>item.path===current)?current:candidates[0]?.path||'';select.value=chosen;if(chosen&&chosen!==current)setDependencyCheckpoint(chosen);const missing=candidates.length?'':`No compatible ${spec.kinds.join(' or ')} checkpoint exists yet. Complete the preceding pipeline stage first.`;$('#dependencyCheckpointHint').textContent=missing||spec.hint;$('#dependencyCheckpointMissing').textContent=missing;$('#dependencyCheckpointMissing').hidden=!missing}
function syncEvaluationCheckpoints(){const run=state.runs.find(item=>item.name===$('#evaluationRun').value),select=$('#evaluationCheckpoint'),previous=select.value,items=run?.checkpoints||[];select.innerHTML=items.length?items.map(name=>`<option value="${esc(name)}">${esc(name)}${name==='best.pt'?' · persistence-scored':''}</option>`).join(''):'<option value="">No checkpoints</option>';select.value=items.includes(previous)?previous:items[0]||'';const family=$('#evaluationScope').querySelector('option[value="family"]');family.disabled=!['tree_family','tree_gene'].includes(run?.model_kind);if(family.disabled&&$('#evaluationScope').value==='family')$('#evaluationScope').value='specimen';$('#evaluationRunButton').disabled=!items.length}
function syncEvaluationRuns(){const select=$('#evaluationRun'),previous=select.value,items=state.runs.filter(run=>['tree_specialist','tree_family','tree_gene'].includes(run.model_kind)&&run.checkpoints.length);select.innerHTML=items.length?items.map(run=>`<option value="${esc(run.name)}">${esc(run.name)} · ${esc(prettyName(run.model_kind))}</option>`).join(''):'<option value="">No tree checkpoints found</option>';select.value=items.some(run=>run.name===previous)?previous:items[0]?.name||'';syncEvaluationCheckpoints()}
function metricExtreme(trials,name,mode='min',field='metrics'){const values=trials.map(trial=>trial[field]?.[name]).filter(value=>Number.isFinite(Number(value))).map(Number);return values.length?(mode==='max'?Math.max(...values):Math.min(...values)):NaN}
function evaluationReport(result){const reports=result.reports.map(value=>value.report),allTrials=reports.flatMap(report=>report.trials),failureCount=allTrials.filter(trial=>!trial.accepted).length,trialCount=allTrials.length;let html=`<div class="evaluation-summary"><div><b class="${result.accepted?'':'failed'}">${result.accepted?'PASS':'FAIL'}</b><small>overall verdict</small></div><div><b>${Number(result.worst_score).toFixed(3)}</b><small>worst score</small></div><div><b>${trialCount-failureCount}/${trialCount}</b><small>accepted trials</small></div><div><b>${result.horizons.join(' + ')}</b><small>undamaged steps</small></div></div>`;for(const [index,value] of result.reports.entries()){const report=value.report,trials=report.trials,criteria=report.criteria,checks=[['Finite state',metricExtreme(trials,'finite_state'),1,'≥'],['Bounded state',metricExtreme(trials,'bounded_state'),1,'≥'],['Max channel magnitude',metricExtreme(trials,'max_channel_magnitude','max'),criteria.state_limit,'≤'],['Occupancy violation',metricExtreme(trials,'occupancy_range_violation_fraction','max'),criteria.max_occupancy_violation_fraction,'≤'],['Target IoU',metricExtreme(trials,'target_iou'),criteria.min_target_iou,'≥'],['Late drift',metricExtreme(trials,'late_drift','max'),criteria.max_late_drift,'≤'],['Regeneration',metricExtreme(trials,'regeneration_score'),criteria.min_regeneration_score,'≥'],['Largest component',metricExtreme(trials,'largest_component_fraction','min','descriptors'),criteria.min_largest_component_fraction,'≥']];html+=`<section class="evaluation-report"><h3>${result.horizons[index].toLocaleString()}-step horizon · ${trials.length} trials · ${report.accepted?'PASS':'FAIL'}</h3><div class="table-wrap"><table><thead><tr><th>Criterion</th><th>Worst observed</th><th>Required</th><th>Result</th></tr></thead><tbody>${checks.map(([label,observed,required,direction])=>{const pass=direction==='≤'?observed<=required:observed>=required;return`<tr><td>${label}</td><td>${Number(observed).toFixed(4)}</td><td>${direction} ${Number(required).toFixed(4)}</td><td class="status ${pass?'':'failed'}">${pass?'PASS':'FAIL'}</td></tr>`}).join('')}</tbody></table></div>`;const failed=trials.filter(trial=>trial.failure_reasons.length);if(failed.length)html+=`<details class="lab-section"><summary>${failed.length} failed cases</summary><div class="lab-section-body"><div class="table-wrap"><table><thead><tr><th>Case</th><th>Family</th><th>Environment seed</th><th>Reasons</th></tr></thead><tbody>${failed.map(trial=>`<tr><td>${esc(trial.case.case_id)}</td><td>${esc(trial.case.genome.family)}</td><td>${esc(trial.case.environment.seed)}</td><td>${esc(trial.failure_reasons.join(', '))}</td></tr>`).join('')}</tbody></table></div></div></details>`;html+='</section>'}html+=`<div class="lab-note ${result.accepted?'active':'pending'}">${result.accepted?'Every selected case passed. This is strong finite-horizon evidence, not proof of infinite persistence.':'Do not promote this checkpoint as stable. Inspect the failed criteria and continue stability/regeneration training.'}</div>`;return html}
async function evaluateCheckpoint(){let seeds;try{seeds=$('#evaluationSeeds').value.split(',').map(value=>value.trim()).filter(Boolean).map(Number);if(!seeds.length||seeds.length>8||seeds.some(value=>!Number.isInteger(value)||value<0||value>=2**31))throw new Error('Enter 1 to 8 comma-separated integer seeds');const button=$('#evaluationRunButton');button.disabled=true;button.textContent='Evaluating…';$('#evaluationStatus').textContent='Running…';$('#evaluationStatus').className='badge';$('#evaluationResults').innerHTML='<div class="empty">Running long-horizon inference and damage recovery. Keep this page open…</div>';const result=await labPost('/api/evaluate',{run:$('#evaluationRun').value,checkpoint:$('#evaluationCheckpoint').value,device:$('#evaluationDevice').value,scope:$('#evaluationScope').value,horizons:$('#evaluationHorizons').value.split(',').map(Number),recovery_steps:Number($('#evaluationRecovery').value),fire_seeds:seeds});$('#evaluationStatus').textContent=result.accepted?'Passed':'Failed';$('#evaluationStatus').className=result.accepted?'badge ok':'badge failed';$('#evaluationResults').innerHTML=evaluationReport(result)}catch(error){$('#evaluationStatus').textContent='Error';$('#evaluationStatus').className='badge failed';$('#evaluationResults').innerHTML=`<div class="lab-note pending">${esc(error.message)}</div>`;toast(error.message,true)}finally{$('#evaluationRunButton').textContent='Evaluate checkpoint';syncEvaluationCheckpoints()}}
const sliderSpecs=[['iterations','Training iterations',1,5000,1],['world_size','World size',8,64,2],['batch_size','Batch size',1,16,1],['hidden_channels','Voxel memory channels',0,32,1],['fire_rate','Fire rate',.05,1,.05],['growth_steps','Growth steps',1,128,1],['recovery_steps','Recovery steps',1,128,1],['organisms','Organisms',1,8,1],['steps','Simulation steps',1,256,1]];
function yamlNumber(key){const match=$('#editor').value.match(new RegExp(`^(\\s*${key}:\\s*)([-+]?\\d*\\.?\\d+)(\\s*(?:#.*)?)$`,'m'));return match?Number(match[2]):null}
function setYamlNumber(key,value){const pattern=new RegExp(`^(\\s*${key}:\\s*)([-+]?\\d*\\.?\\d+)(\\s*(?:#.*)?)$`,'m');$('#editor').value=$('#editor').value.replace(pattern,(_,before,_old,after)=>before+value+after)}
const hiddenLayersPattern=/^hidden_layers:[^\n]*(?:\n(?:[ \t]+[^\n]*|-[ \t]+[^\n]*|#[^\n]*|(?=\n|$)))*/m;
function hiddenLayerText(){
  const match=$('#editor').value.match(hiddenLayersPattern),fallback=/^model_width:/m.test($('#editor').value)?String(yamlNumber('model_width')):null;
  if(!match)return fallback;
  const value=match[0].replace(/^hidden_layers:[ \t]*/,'').replace(/#[^\n]*/g,'').trim();
  if(['','null','~'].includes(value))return fallback??'32';
  if(/^\[\s*\d+(?:\s*,\s*\d+)*\s*\]$/.test(value))return value.slice(1,-1).split(',').map(item=>item.trim()).join(', ');
  const lines=match[0].replace(/#[^\n]*/g,'').split('\n');
  if(lines.shift().trim()!=='hidden_layers:')return null;
  const items=lines.map(item=>item.trim()).filter(Boolean);
  return items.length&&items.every(item=>/^-\s+\d+$/.test(item))?items.map(item=>item.replace(/^-\s+/,'')).join(', '):null;
}
function setHiddenLayers(value){
  const text=value.trim(),widths=text.split(',').map(Number);
  if(!/^\d+(?:\s*,\s*\d+)*$/.test(text)||widths.some(width=>!Number.isSafeInteger(width)||width<1))throw new Error('Enter positive neuron counts separated by commas, e.g. 32, 32');
  const editor=$('#editor'),pattern=hiddenLayersPattern,line=`hidden_layers: [${widths.join(', ')}]`;
  editor.value=pattern.test(editor.value)?editor.value.replace(pattern,line):editor.value+`${editor.value.endsWith('\n')?'':'\n'}${line}\n`;
  setYamlNumber('model_width',widths[0]);
}
const sliderHints={iterations:'How many training updates to run. More takes longer and usually learns more.',world_size:'Width of the cube world, in voxels.',batch_size:'Trees trained together in each update.',hidden_channels:'Private memory numbers each voxel can use to coordinate with its neighbours.',fire_rate:'Chance that a voxel updates on each step. Below 1 makes growth slightly random and more robust.',growth_steps:'Steps a tree grows from its seed before it is scored.',recovery_steps:'Steps a damaged tree gets to regrow.',organisms:'Trees placed in the same world.',steps:'Simulation steps per training example.'};
function renderSliders(){const architecture=hiddenLayerText()!==null?`<div class="field quick-wide"><div class="label-row"><label for="hiddenLayers">Hidden layers (neurons each)</label>${helpTip('hiddenLayersHint','hidden layers','32, 32 gives two layers of 32 neurons. Checkpoints must use the same layer sizes.')}</div><input id="hiddenLayers" value="${esc(hiddenLayerText())}" placeholder="32, 32" aria-describedby="hiddenLayersHint" autocomplete="off"></div>`:'';const controls=sliderSpecs.flatMap(([key,label,min,max,step])=>{const value=yamlNumber(key);if(value===null)return[];const id=`quick-${key}`,hint=sliderHints[key];return[`<div class="slider"><div class="slider-head"><div class="label-row"><label for="${id}">${label}</label>${hint?helpTip(`${id}-hint`,label,hint):''}</div><output for="${id}">${value}</output></div><input id="${id}" type="range" data-yaml-key="${key}" min="${Math.min(min,value)}" max="${Math.max(max,value)}" step="${step}" value="${value}"${hint?` aria-describedby="${id}-hint"`:''}></div>`]}).join('');$('#quickControls').innerHTML=architecture+controls||'<p class="hint quick-wide">This preset has no quick settings. Edit the full configuration instead.</p>';const input=$('#hiddenLayers');if(input)input.onchange=()=>{try{setHiddenLayers(input.value);input.setCustomValidity('')}catch(error){input.setCustomValidity(error.message);input.reportValidity()}};document.querySelectorAll('[data-yaml-key]').forEach(input=>input.oninput=()=>{const value=Number(input.value);setYamlNumber(input.dataset.yamlKey,value);input.closest('.slider').querySelector('output').value=value})}
const presetNotes={'full_experiment.yaml':'Trains the specialist, tree family, regeneration, and environment stages in dependency order. This can run for hours.'};function loadConfig(){const c=state.configs.find(c=>c.name===$('#configSelect').value);if(!c){$('#editor').value='';return}$('#editor').value=c.content;$('#editor').dataset.config=c.name;$('#kindLabel').textContent=c.kind==='experiments'?'Full pipeline':stageNames[c.kind]||c.kind;$('#kindLabel').dataset.stage=c.kind;const smoke=c.name.startsWith('smoke_'),requested=(c.content.match(/^\s*device:\s*(auto|cpu|cuda|mps)\s*$/m)||[])[1]||'auto';$('#device').value=requested;renderSliders();syncDependencyCheckpoints();$('#warning').textContent=smoke?'Smoke presets only validate that the pipeline runs; they use tiny, untrained or barely trained models and are not meaningful scientific results.':presetNotes[c.name]||''}
function liveLabel(l){return [l.phase,l.genome,l.damage,l.severity!=null?`severity ${l.severity}`:null,l.step!=null&&l.total_steps!=null?`step ${l.step}/${l.total_steps}`:null,l.steps_per_second!=null?`${Number(l.steps_per_second).toFixed(1)} steps/s`:null,l.iteration!=null?`iteration ${l.iteration}`:null].filter(Boolean).join(' · ')}
function labPost(path,value={}){return api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,...value})})}
function syncLabCheckpoints(){const select=$('#labCheckpoint'),run=state.runs.find(item=>item.name===$('#labRun').value),sameRun=select.dataset.run===run?.name,previous=select.value,items=run?.checkpoints||[];select.innerHTML=items.map(name=>`<option value="${esc(name)}">${esc(name)}${name==='best.pt'?' · persistence-scored':''}</option>`).join('');if(sameRun&&items.includes(previous))select.value=previous;else if(lab&&run&&lab.run===run.name&&items.includes(lab.checkpoint))select.value=lab.checkpoint;select.dataset.run=run?.name||'';select.disabled=!items.length;if(!items.length)select.innerHTML='<option>No checkpoints</option>';$('#labDeleteCheckpoint').disabled=labLoading||!items.length}
function syncLabRuns(){const select=$('#labRun'),previous=select.value,ready=state.runs.filter(r=>r.lab_ready);select.innerHTML=ready.map(r=>`<option value="${esc(r.name)}">${esc(r.name)} · ${esc(r.kind)}</option>`).join('');if(ready.some(r=>r.name===previous))select.value=previous;else if(lab&&ready.some(r=>r.name===lab.run))select.value=lab.run;$('#labLoad').disabled=labLoading||!ready.length;if(!ready.length)select.innerHTML='<option>No checkpoint-backed runs</option>';syncLabCheckpoints()}
const copyValue=value=>JSON.parse(JSON.stringify(value)),prettyName=name=>name.replaceAll('_',' ').replace(/^./,letter=>letter.toUpperCase());
function environmentBounds(name){if(name==='obstacle_density')return[0,.3,.01];if(name.endsWith('_direction_x')||name.endsWith('_direction_y'))return[-1,1,.01];return[0,1,.01]}
async function loadTreeSchema(){if(treeSchema)return;treeSchema=await api('/api/tree/schema');$('#treeFamily').innerHTML=treeSchema.families.map(name=>`<option value="${esc(name)}">${esc(prettyName(name))}</option>`).join('');$('#treeGeneControls').innerHTML=treeSchema.genes.map(spec=>`<div class="gene-row"><span>${esc(spec.label)}</span><input type="range" min="${spec.minimum}" max="${spec.maximum}" step="0.01" data-tree-range="${esc(spec.name)}" aria-label="${esc(spec.label)} slider"><input type="number" min="${spec.minimum}" max="${spec.maximum}" step="0.01" data-tree-number="${esc(spec.name)}" aria-label="${esc(spec.label)} value"><label class="gene-lock" title="Lock ${esc(spec.label)}"><input type="checkbox" data-tree-lock="${esc(spec.name)}" aria-label="Lock ${esc(spec.label)}">Lock</label></div>`).join('');$('#environmentControls').innerHTML=treeSchema.environment_parameters.map(name=>{const[min,max,step]=environmentBounds(name),label=prettyName(name);return`<div class="gene-row"><span>${esc(label)}</span><input type="range" min="${min}" max="${max}" step="${step}" data-environment-range="${esc(name)}" aria-label="${esc(label)} slider"><input type="number" min="${min}" max="${max}" step="${step}" data-environment-number="${esc(name)}" aria-label="${esc(label)} value"><span></span></div>`}).join('')+'<div class="field"><div class="label-row"><label for="environmentSeed">Environment field seed</label>'+helpTip('environmentSeedHint','the environment seed','Seed for the randomly generated parts of the environment.')+'</div><input id="environmentSeed" type="number" min="0" max="2147483647" step="1" aria-describedby="environmentSeedHint"></div>';document.querySelectorAll('[data-tree-range]').forEach(input=>input.oninput=()=>{document.querySelector(`[data-tree-number="${input.dataset.treeRange}"]`).value=input.value;markTreeDirty()});document.querySelectorAll('[data-tree-number]').forEach(input=>input.oninput=()=>{const range=document.querySelector(`[data-tree-range="${input.dataset.treeNumber}"]`);if(input.value!=='')range.value=input.value;markTreeDirty()});$('#treeFamily').onchange=markTreeDirty;$('#treeStyleSeed').oninput=markTreeDirty;document.querySelectorAll('[data-environment-range]').forEach(input=>input.oninput=()=>{document.querySelector(`[data-environment-number="${input.dataset.environmentRange}"]`).value=input.value;markEnvironmentDirty()});document.querySelectorAll('[data-environment-number]').forEach(input=>input.oninput=()=>{const range=document.querySelector(`[data-environment-range="${input.dataset.environmentNumber}"]`);if(input.value!=='')range.value=input.value;markEnvironmentDirty()});$('#environmentSeed').oninput=markEnvironmentDirty}
const loadTreeSchemaNow=loadTreeSchema;let treeSchemaPromise=null;loadTreeSchema=async function(){if(treeSchema)return;if(!treeSchemaPromise)treeSchemaPromise=loadTreeSchemaNow().finally(()=>treeSchemaPromise=null);await treeSchemaPromise};
function readTreeDraft(){if(!treeSchema)throw new Error('Tree schema is still loading');const genes={};for(const spec of treeSchema.genes){const value=Number(document.querySelector(`[data-tree-number="${spec.name}"]`).value);if(!Number.isFinite(value)||value<spec.minimum||value>spec.maximum)throw new Error(`${spec.label} must be from ${spec.minimum} to ${spec.maximum}`);genes[spec.name]=value}const styleSeed=Number($('#treeStyleSeed').value);if(!Number.isInteger(styleSeed)||styleSeed<0||styleSeed>=2**31)throw new Error('Style seed must be an integer from 0 through 2147483647');return{schema_version:treeSchema.genome_schema_version,family:$('#treeFamily').value,style_seed:styleSeed,genes}}
function setTreeDraft(value,dirty=false){if(!treeSchema||!value)return;const defaults=treeSchema.default_genome,genes={...defaults.genes,...(value.genes||{})};if(!treeSchema.families.includes(value.family))throw new Error('Genome JSON has an unknown tree family');for(const spec of treeSchema.genes){const number=document.querySelector(`[data-tree-number="${spec.name}"]`),range=document.querySelector(`[data-tree-range="${spec.name}"]`);number.value=genes[spec.name];range.value=genes[spec.name]}$('#treeFamily').value=value.family;$('#treeStyleSeed').value=value.style_seed;treeDraft={schema_version:value.schema_version??treeSchema.genome_schema_version,family:value.family,style_seed:Number(value.style_seed),genes};treeDirty=dirty;updateTreeStatus()}
function markTreeDirty(){if(!lab?.continuous_genome)return;treeDirty=true;$('#treeArchive').disabled=true;try{treeDraft=readTreeDraft()}catch(_error){}updateTreeStatus()}
function lockedTreeGenes(){return[...document.querySelectorAll('[data-tree-lock]:checked')].map(input=>input.dataset.treeLock)}
function updateTreeStatus(){const note=$('#treeGenomeStatus');if(!lab?.active_tree_genome){note.textContent='Genome controls load with a tree checkpoint.';note.className='lab-note';return}if(!lab.continuous_genome){note.textContent='Fixed specialist genome · inspect, download, and validate it here. Train or open a single-tree gene or tree-family checkpoint to edit.';note.className='lab-note active';return}if(treeDirty){note.textContent='Edited locally · Apply Genome to stage these inherited values.';note.className='lab-note pending'}else if(lab.genome_pending){note.textContent='Genome staged · the mature organism still uses the active genome until Reset seed or a seed is placed.';note.className='lab-note pending'}else{note.textContent=$('#treeLiveRemodel').checked?'Genome is active · live-remodel mode was explicitly enabled.':'Genome is active · edits are isolated from the mature organism.';note.className='lab-note active'}}
function setTreeEditingEnabled(enabled){for(const element of [$('#treeFamily'),$('#treeStyleSeed'),$('#treeApply'),$('#treeRandomize'),$('#treeMutate'),$('#treeStoreA'),$('#treeStoreB'),$('#treeInterpolation'),$('#treeLoad'),$('#treeLiveRemodel'),...document.querySelectorAll('[data-tree-range],[data-tree-number],[data-tree-lock]')])element.disabled=!enabled;$('#treeInterpolate').disabled=!enabled||!treeSlotA||!treeSlotB}
function readEnvironmentDraft(){const value={schema_version:treeSchema.environment_schema_version};for(const name of treeSchema.environment_parameters){const number=Number(document.querySelector(`[data-environment-number="${name}"]`).value),[minimum,maximum]=environmentBounds(name);if(!Number.isFinite(number)||number<minimum||number>maximum)throw new Error(`${prettyName(name)} must be from ${minimum} to ${maximum}`);value[name]=number}const seed=Number($('#environmentSeed').value);if(!Number.isInteger(seed)||seed<0||seed>=2**31)throw new Error('Environment seed must be an integer from 0 through 2147483647');value.seed=seed;return value}
function setEnvironmentDraft(value,dirty=false){if(!treeSchema||!value)return;const merged={...treeSchema.default_environment,...value};for(const name of treeSchema.environment_parameters){document.querySelector(`[data-environment-number="${name}"]`).value=merged[name];document.querySelector(`[data-environment-range="${name}"]`).value=merged[name]}$('#environmentSeed').value=merged.seed;environmentDraft=merged;environmentDirty=dirty;$('#environmentApply').textContent=dirty?'Apply environment *':'Apply environment'}
function markEnvironmentDirty(){if(!lab?.environment)return;environmentDirty=true;$('#treeArchive').disabled=true;try{environmentDraft=readEnvironmentDraft()}catch(_error){}$('#environmentApply').textContent='Apply environment *'}
function validationBinding(value){return value?.report?value:value?.validation?.report?value.validation:null}
function sameJson(left,right){return JSON.stringify(left)===JSON.stringify(right)}
function renderMorphologyStats(report){const descriptors=report?.mean_descriptors||{},cell=(value,digits=1)=>Number.isFinite(Number(value))?Number(value).toFixed(digits):'—';$('#treeMorphologyStats').innerHTML=`<div class="lab-stat"><b>${cell(report?.score,3)}</b><small>persistence</small></div><div class="lab-stat"><b>${cell(descriptors.height)}</b><small>height</small></div><div class="lab-stat"><b>${cell(descriptors.canopy_spread)}</b><small>canopy spread</small></div><div class="lab-stat"><b>${cell(descriptors.occupied_volume,0)}</b><small>occupied volume</small></div>`}
function renderValidation(value){const bound=validationBinding(value),report=bound?.report||value?.validation;renderMorphologyStats(report);if(!report){$('#treeValidationStatus').textContent='Validation has not run for this candidate.';$('#treeArchive').disabled=true;return}const failures=Object.keys(report.failures||{}).length,status=report.accepted?'ARCHIVE-ELIGIBLE':report.validated?'REJECTED':'INCOMPLETE',matches=bound&&bound.checkpoint===lab?.checkpoint&&bound.checkpoint_sha256===lab?.checkpoint_sha256&&sameJson(bound.genome,lab?.pending_tree_genome||lab?.active_tree_genome)&&sameJson(bound.environment,lab?.environment||treeSchema?.default_environment);$('#treeValidationStatus').textContent=`${status} · score ${Number(report.score??0).toFixed(3)} · ${report.trials?.length||0} trials${failures?` · ${failures} failed cases`:''}${report.accepted&&!matches?' · candidate changed since validation':''}`;$('#treeArchive').disabled=!report.accepted||!matches;$('#treeArchive').title=$('#treeArchive').disabled?'Validate this exact genome, environment, and checkpoint first':'Save accepted candidate to the Variant Archive'}
function syncTreePanels(meta,changed){const hasTree=Boolean(meta.active_tree_genome),editable=Boolean(meta.continuous_genome);$('#treeGenomePanel').classList.toggle('lab-hidden',!hasTree);$('#environmentPanel').classList.toggle('lab-hidden',!meta.environment);$('#labModelSummary').innerHTML=`<span>${esc(prettyName(meta.model_kind||'specialist'))}</span><b>${esc(meta.checkpoint||'checkpoint')}</b>`;if(hasTree&&(changed||!treeDirty))setTreeDraft(meta.pending_tree_genome||meta.active_tree_genome,false);setTreeEditingEnabled(editable);$('#treeFamily').disabled=!editable||Boolean(meta.fixed_tree_family);if(editable&&!meta.trained_light_tropism){for(const element of document.querySelectorAll('[data-tree-range="light_tropism"],[data-tree-number="light_tropism"],[data-tree-lock="light_tropism"]'))element.disabled=true}updateTreeStatus();if(meta.environment&&(changed||!environmentDirty))setEnvironmentDraft(meta.environment,false);renderValidation(meta.validation)}
function labSource(){return'organism'}function labTargetMode(){return false}function labEditableSource(){return true}function labView(){return $('#labView').value}function labVoxelMode(){return !!lab&&labView()==='voxels'}function labLayer(){return lab&&!labVoxelMode()?Number($('#labLayer').value):0}
function syncLabLayer(center=false){const tool=$('#labTool'),rotate=tool.querySelector('option[value="rotate"]'),inVoxels=labView()==='voxels';rotate.disabled=rotate.hidden=!inVoxels;$('#labLayer').closest('.field').classList.toggle('lab-hidden',inVoxels);if(!inVoxels&&tool.value==='rotate')tool.value='erase';tool.disabled=!labEditableSource();syncLabTool();$('#labRadius').disabled=!labEditableSource();if(!lab)return;const input=$('#labLayer'),voxel=labVoxelMode();input.disabled=voxel;if(voxel){$('#labLayerValue').value='—';return}const count=lab.layers[labView()]||1;input.max=count-1;if(center||Number(input.value)>=count)input.value=Math.floor(count/2);$('#labLayerValue').value=input.value}
const cubeCorners=[[-.48,-.48,-.48],[.48,-.48,-.48],[.48,.48,-.48],[-.48,.48,-.48],[-.48,-.48,.48],[.48,-.48,.48],[.48,.48,.48],[-.48,.48,.48]],cubeFaces=[[[4,5,6,7],[0,0,1]],[[0,3,2,1],[0,0,-1]],[[1,2,6,5],[1,0,0]],[[0,4,7,3],[-1,0,0]],[[3,7,6,2],[0,1,0]],[[0,1,5,4],[0,-1,0]]],voxelColors=[[143,165,143],[109,76,65],[200,162,124],[92,184,92],[120,140,200],[180,120,160]];
function rotateVoxel(x,y,z){const cy=Math.cos(labYaw),sy=Math.sin(labYaw),cp=Math.cos(labPitch),sp=Math.sin(labPitch),rx=x*cy-z*sy,rz=x*sy+z*cy;return[rx,y*cp-rz*sp,y*sp+rz*cp]}
function renderVoxelCanvas(canvas,data,minimum=180){if(!data)return;const context=canvas.getContext('2d'),ratio=Math.min(window.devicePixelRatio||1,2),side=Math.max(minimum,Math.round(canvas.getBoundingClientRect().width*ratio));if(canvas.width!==side||canvas.height!==side){canvas.width=side;canvas.height=side}context.clearRect(0,0,side,side);const[depth,height,width]=data.shape,scale=side*.72/Math.max(depth,height,width)*labZoom,faces=[];for(const[z,y,x,alpha,material]of data.voxels){const center=[x-(width-1)/2,(depth-1)/2-z,y-(height-1)/2];for(const[indices,normal]of cubeFaces){const rotatedNormal=rotateVoxel(...normal);if(rotatedNormal[2]<=0)continue;const points=indices.map(index=>{const corner=cubeCorners[index],rotated=rotateVoxel(center[0]+corner[0],center[1]+corner[1],center[2]+corner[2]);return[side/2+rotated[0]*scale,side/2-rotated[1]*scale,rotated[2]]});faces.push({points,voxel:[z,y,x],depth:points.reduce((sum,p)=>sum+p[2],0)/4,alpha,material,light:Math.max(.25,Math.min(.8,.45-rotatedNormal[0]*.12+rotatedNormal[1]*.22+rotatedNormal[2]*.25))})}}faces.sort((a,b)=>a.depth-b.depth);if(canvas.id==='labCanvas')labPickFaces=faces;for(const face of faces){context.beginPath();face.points.forEach((point,index)=>index?context.lineTo(point[0],point[1]):context.moveTo(point[0],point[1]));context.closePath();const color=voxelColors[Math.trunc(face.material)%voxelColors.length]||voxelColors[0],shade=.55+face.light*.75,channel=value=>Math.min(255,Math.round(value*shade));context.fillStyle=`rgba(${channel(color[0])},${channel(color[1])},${channel(color[2])},${Math.max(.35,Math.min(1,face.alpha))})`;context.fill();context.strokeStyle='rgba(0,0,0,.3)';context.lineWidth=Math.max(1,ratio*.55);context.stroke()}if(!faces.length){context.fillStyle=getComputedStyle(document.documentElement).getPropertyValue('--muted').trim()||'#5d645a';context.font=`${14*ratio}px system-ui`;context.textAlign='center';context.fillText('No occupied voxels yet',side/2,side/2)}}
function renderVoxels(){renderVoxelCanvas($('#labCanvas'),labVoxelData,320)}function renderTargetVoxels(){renderVoxelCanvas($('#labTargetCanvas'),labTargetVoxelData,180)}
function targetIdentity(meta){return JSON.stringify([meta.run,meta.checkpoint,meta.active_tree_genome,meta.environment,meta.target_name])}
async function drawTargetPreview(force=false){if(!lab)return;const key=targetIdentity(lab);if(!force&&key===labTargetKey)return;labTargetKey=key;$('#labTargetCaption').textContent=lab.target_name||'Target';const canvas=$('#labTargetCanvas'),version=lab.frame_version;const data=await api(`/api/lab/voxels?source=target&v=${version}`);if(!lab||targetIdentity(lab)!==key)return;labTargetVoxelData=data;renderTargetVoxels()}
async function drawLab(){if(!lab)return;const canvas=$('#labCanvas'),context=canvas.getContext('2d'),view=labView(),layer=labLayer(),source=labSource(),version=lab.frame_version;canvas.classList.toggle('voxel-mode',view==='voxels');$('.lab-help').textContent=source.startsWith('environment:')?`${prettyName(source.split(':')[1])} environment overlay · reference only; environment edits use the Environment Lab controls.`:source==='target'?(view==='voxels'?`Training target: ${lab.target_name} · drag to rotate · wheel to zoom.`:`Training target: ${lab.target_name} · reference only; switch to Organism to edit.`):(view==='voxels'?voxelHelp():'Double-click to place a seed. Choose Damage / erase, then click or drag to remove every channel in that region. For 3D projections, edits occur on the selected layer.');if(view==='voxels'){const data=await api(`/api/lab/voxels?source=${encodeURIComponent(source)}&v=${version}`);if(!lab||lab.frame_version!==version||labView()!=='voxels'||source!==labSource())return;labVoxelData=data;renderVoxels();return}labVoxelData=null;const image=new Image();await new Promise((resolve,reject)=>{image.onload=resolve;image.onerror=()=>reject(new Error('Could not render lab frame'));image.src=`/api/lab/frame?view=${encodeURIComponent(view)}&layer=${layer}&source=${encodeURIComponent(source)}&v=${version}`});if(!lab||lab.frame_version!==version||view!==labView()||layer!==labLayer()||source!==labSource())return;canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;context.imageSmoothingEnabled=false;context.drawImage(image,0,0)}
const labSpeedChoices=[[1/60,'1/60×'],[1/30,'1/30×'],[1/15,'1/15×'],[1/10,'1/10×'],[1/5,'1/5×'],[1/2,'1/2×'],[1,'1×'],[2,'2×'],[3,'3×'],[4,'4×'],[5,'5×']];function labSpeedChoice(){return labSpeedChoices[Number($('#labSpeed').value)]}function syncLabSpeed(){const[speed,label]=labSpeedChoice(),target=labDeviceRate*speed/5;$('#labSpeedValue').value=speed===5?`${label} · max`:labDeviceRate?`${label} · ~${target<10?target.toFixed(1):Math.round(target)} steps/s`:`${label} · measuring`}
function renderLabStats(){if(!lab)return;const source=labSource(),target=source==='target',overlay=source.startsWith('environment:'),cells=overlay?'—':target?lab.target_cells:lab.occupied_cells,label=overlay?`${prettyName(source.split(':')[1])} overlay`:target?'target cells':'organism cells';$('#labStats').innerHTML=`<div class="lab-stat"><b>${lab.steps}</b><small>step</small></div><div class="lab-stat"><b>${Number(lab.steps_per_second).toFixed(1)}</b><small>device steps/s</small></div><div class="lab-stat"><b>${cells}</b><small>${esc(label)}</small></div><div class="lab-stat"><b>${esc(lab.device)}</b><small>device</small></div>`}
async function setLab(meta){await loadTreeSchema();const changed=!lab||lab.run!==meta.run||lab.checkpoint!==meta.checkpoint||lab.model_kind!==meta.model_kind;if(changed){labDeviceRate=0;treeDirty=false;environmentDirty=false;labTargetKey=''}lab=meta;if(Number(meta.steps_per_second)>0)labDeviceRate=Number(meta.steps_per_second);syncLabSpeed();$('#labStatus').textContent=meta.run;$('#labStatus').className='badge ok';$('#labEmpty').hidden=true;$('#labTargetEmpty').hidden=true;['#labPlay','#labStep','#labReset','#labClear'].forEach(id=>$(id).disabled=false);$('#treeValidate').disabled=!meta.active_tree_genome||labValidating;$('#openTreeGenomeWindow').disabled=!meta.active_tree_genome;$('#openEnvironmentWindow').disabled=!meta.environment;$('#lab3dControls').classList.remove('lab-hidden');$('#labRun').value=meta.run;syncLabCheckpoints();$('#labCheckpoint').value=meta.checkpoint;if(changed){$('#labView').value='voxels';labYaw=-.7;labPitch=.55;labZoom=1;syncLabLayer(true)}else{syncLabLayer()}syncTreePanels(meta,changed);renderLabStats();await drawLab();try{await drawTargetPreview(changed)}catch(error){labTargetKey='';$('#labTargetCaption').textContent='Target unavailable';console.warn(error)}}
function pauseLab(){labPlaying=false;labPlayGeneration++;clearTimeout(labLoopTimer);labLoopTimer=null;$('#labPlay').textContent='Play'}
async function openLab(runName=null){if(labLoading)return;labLoading=true;if(runName){$('#labRun').value=runName;syncLabCheckpoints()}pauseLab();syncLabRuns();while(labBusy)await new Promise(resolve=>setTimeout(resolve,10));$('#labStatus').textContent='Loading…';$('#labStatus').className='badge';try{const meta=await labPost('/api/lab/load',{run:$('#labRun').value,checkpoint:$('#labCheckpoint').value||undefined,device:$('#labDevice').value});await setLab(meta);if(!document.body.classList.contains('utility-window'))showPage('checkpoints');$('#designLab').scrollIntoView({behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'start'})}catch(error){$('#labStatus').textContent='Error';$('#labStatus').className='badge failed';toast(error.message,true)}finally{labLoading=false;syncLabRuns()}}
function clearLabView(){pauseLab();lab=null;labVoxelData=null;labTargetVoxelData=null;labTargetKey='';$('#labStatus').textContent='No checkpoint';$('#labStatus').className='badge';$('#labEmpty').hidden=false;$('#labTargetEmpty').hidden=false;$('#labTargetCaption').textContent='Loads with checkpoint';$('#labModelSummary').innerHTML='<span>Model</span><b>Open a checkpoint</b>';for(const id of ['#labPlay','#labStep','#labReset','#labClear','#openTreeGenomeWindow','#openEnvironmentWindow'])$(id).disabled=true;for(const id of ['#labCanvas','#labTargetCanvas']){const canvas=$(id);canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height)}}
async function deleteLabCheckpoint(){const run=$('#labRun').value,checkpoint=$('#labCheckpoint').value;if(!run||!checkpoint)return;if(!confirm(`Permanently delete ${run} / ${checkpoint}?\n\nPipeline presets that reference this file will stop working until you choose another checkpoint.`))return;const button=$('#labDeleteCheckpoint');button.disabled=true;try{const result=await labPost('/api/checkpoint/delete',{run,checkpoint});if(result.closed_lab)clearLabView();toast(`Deleted ${run} / ${checkpoint}`);await refresh()}catch(error){toast(error.message,true)}finally{syncLabCheckpoints()}}
async function labAction(action,extra={},wait=false){if(!lab||(labTargetMode()&&(action==='seed'||action==='erase')))return false;while(wait&&labBusy)await new Promise(resolve=>setTimeout(resolve,10));if(labBusy)return false;labBusy=true;try{await setLab(await labPost('/api/lab/action',{action,...extra}));return true}catch(error){pauseLab();toast(error.message,true);return false}finally{labBusy=false}}
async function labControl(action,extra={}){pauseLab();return labAction(action,extra,true)}
function operationSeed(){const value=Number($('#treeOperationSeed').value);if(!Number.isInteger(value)||value<0||value>=2**31)throw new Error('Operation seed must be an integer from 0 through 2147483647');return value}
async function commitTreeDraft(){if(!lab?.continuous_genome)return false;let genome;try{genome=readTreeDraft()}catch(error){toast(error.message,true);return false}treeDirty=false;const completed=await labControl('tree_genome',{genome,live_remodel:$('#treeLiveRemodel').checked});if(!completed){treeDirty=true;updateTreeStatus()}else{loadedVariantId=null;$('#archiveCreationMethod').value='manual';$('#archiveParents').value=''}return completed}
async function randomizeTree(){try{if(treeDirty&&!await commitTreeDraft())return;treeDirty=false;if(await labControl('tree_random',{seed:operationSeed(),locked:lockedTreeGenes()})){loadedVariantId=null;$('#archiveCreationMethod').value='random';$('#archiveParents').value=''}}catch(error){toast(error.message,true)}}
async function mutateTree(){try{if(treeDirty&&!await commitTreeDraft())return;const parent=loadedVariantId;treeDirty=false;if(await labControl('tree_mutate',{strength:Number($('#treeMutation').value),seed:operationSeed(),locked:lockedTreeGenes()})){loadedVariantId=null;$('#archiveCreationMethod').value='mutation';$('#archiveParents').value=parent||''}}catch(error){toast(error.message,true)}}
function updateTreeSlots(){const label=value=>value?`${prettyName(value.family)} #${value.style_seed}`:'empty';$('#treeSlotState').textContent=`A: ${label(treeSlotA)} · B: ${label(treeSlotB)}`;$('#treeInterpolate').disabled=!lab?.continuous_genome||!treeSlotA||!treeSlotB}
function storeTreeSlot(which){try{const value=readTreeDraft();if(which==='A'){treeSlotA=copyValue(value);treeSlotAParent=loadedVariantId}else{treeSlotB=copyValue(value);treeSlotBParent=loadedVariantId}updateTreeSlots()}catch(error){toast(error.message,true)}}
async function interpolateTree(){if(!treeSlotA||!treeSlotB)return;if(treeSlotA.family!==treeSlotB.family){toast('A/B interpolation requires the same discrete tree family',true);return}treeDirty=false;if(await labControl('tree_interpolate',{left:treeSlotA,right:treeSlotB,amount:Number($('#treeInterpolation').value)})){loadedVariantId=null;$('#archiveCreationMethod').value='interpolation';const parents=[treeSlotAParent,treeSlotBParent].filter((value,index,values)=>value&&values.indexOf(value)===index);$('#archiveParents').value=parents.join(',');if(parents.length<2)toast('Interpolation is staged. Archive it after supplying two distinct archived parent ids.')}}
function downloadTreeGenome(){try{const genome=readTreeDraft(),blob=new Blob([JSON.stringify(genome,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=`${genome.family}-tree-genome.json`;link.click();setTimeout(()=>URL.revokeObjectURL(url),0)}catch(error){toast(error.message,true)}}
async function loadTreeGenomeFile(file){try{const value=JSON.parse(await file.text());if(!value||typeof value!=='object'||Array.isArray(value)||!value.genes||typeof value.genes!=='object')throw new Error('Genome JSON must contain a genes object');setTreeDraft(value,true);toast('Genome JSON loaded locally · Apply Genome when ready')}catch(error){toast(error.message,true)}finally{$('#treeJsonFile').value=''}}
async function applyEnvironment(){let environment;try{environment=readEnvironmentDraft()}catch(error){toast(error.message,true);return false}environmentDirty=false;const completed=await labControl('environment',{environment});if(!completed){environmentDirty=true;$('#environmentApply').textContent='Apply environment *'}return completed}
async function validateTreeCandidate(){if(labValidating||!lab?.active_tree_genome)return;if(treeDirty&&!await commitTreeDraft())return;if(environmentDirty&&!await applyEnvironment())return;const candidate={run:lab.run,checkpoint:lab.checkpoint,genome:copyValue(lab.pending_tree_genome||lab.active_tree_genome),environment:copyValue(lab.environment)};let fireSeeds;try{fireSeeds=$('#treeFireSeeds').value.split(',').map(value=>value.trim()).filter(Boolean).map(Number);if(!fireSeeds.length||fireSeeds.length>8||fireSeeds.some(value=>!Number.isInteger(value)||value<0||value>=2**31))throw new Error('Enter 1 to 8 comma-separated integer fire-mask seeds');const steps=Number($('#treeValidationSteps').value),recoverySteps=Number($('#treeRecoverySteps').value);if(!Number.isInteger(steps)||steps<1||steps>2048||!Number.isInteger(recoverySteps)||recoverySteps<1||recoverySteps>1024)throw new Error('Validation and recovery steps are outside the allowed range');pauseLab();while(labBusy)await new Promise(resolve=>setTimeout(resolve,10));labValidating=true;$('#treeValidate').disabled=true;$('#treeValidationStatus').textContent=`Validating ${steps} steps plus damage recovery across ${fireSeeds.length} fire-mask seeds…`;const result=await labPost('/api/lab/validate',{steps,recovery_steps:recoverySteps,fire_seeds:fireSeeds}),stillCurrent=lab?.run===candidate.run&&lab?.checkpoint===candidate.checkpoint&&sameJson(lab?.pending_tree_genome||lab?.active_tree_genome,candidate.genome)&&sameJson(lab?.environment,candidate.environment);if(stillCurrent){lab.validation=result;renderValidation(result)}else toast(`Validation completed for ${candidate.run} / ${candidate.checkpoint}; the open lab has changed`,true)}catch(error){toast(error.message,true);$('#treeValidationStatus').textContent=`Validation failed to run · ${error.message}`}finally{labValidating=false;$('#treeValidate').disabled=!lab?.active_tree_genome}}
function variantCard(record){const preview=record.preview_urls||{},score=Number(record.validation?.score??0).toFixed(3),method=record.creation?.method||'manual',parents=record.creation?.parents||[];return`<article class="variant-card"><h3>${esc(prettyName(record.genome.family))}</h3><p class="variant-meta">${esc(prettyName(method))} · score ${score} · ${esc(record.model_identity?.model_kind||'model')}${parents.length?` · ${parents.length} parent${parents.length===1?'':'s'}`:''}<br><code>${esc(record.variant_id)}</code></p><div class="variant-previews"><figure><img src="${esc(preview.target||'')}" alt="Target preview for ${esc(record.variant_id)}" loading="lazy"><figcaption>Target</figcaption></figure><figure><img src="${esc(preview.final||'')}" alt="Final-state preview for ${esc(record.variant_id)}" loading="lazy"><figcaption>Saved state</figcaption></figure></div><button type="button" class="btn primary small" data-load-variant="${esc(record.variant_id)}">Load genome + environment</button></article>`}
async function refreshVariantArchive(){try{const params=new URLSearchParams(),filters=[['family',$('#archiveFamily').value],['method',$('#archiveMethod').value],['model_kind',$('#archiveModelKind').value],['min_score',$('#archiveMinScore').value]];for(const[name,value]of filters)if(value!=='')params.set(name,value);const result=await api('/api/archive'+(params.size?`?${params}`:''));archiveItems=result.variants||[];$('#archiveCount').textContent=`${archiveItems.length} variant${archiveItems.length===1?'':'s'}`;$('#archiveList').innerHTML=archiveItems.length?archiveItems.map(variantCard).join(''):`<div class="empty">${[$('#archiveFamily').value,$('#archiveMethod').value,$('#archiveModelKind').value,$('#archiveMinScore').value].some(Boolean)?'No saved variants match these filters.':'No variants yet. Validate a genome in Tree Genome Lab and save it to see it here.'}</div>`;document.querySelectorAll('[data-load-variant]').forEach(button=>button.onclick=()=>loadArchivedVariant(button.dataset.loadVariant))}catch(error){toast(error.message,true)}}
async function saveVariant(){if(treeDirty&&!await commitTreeDraft())return;if(environmentDirty&&!await applyEnvironment())return;try{const parents=$('#archiveParents').value.split(',').map(value=>value.trim()).filter(Boolean),record=await labPost('/api/archive/save',{method:$('#archiveCreationMethod').value,parents});loadedVariantId=record.variant_id;$('#archiveParents').value=record.variant_id;toast(`Archived ${record.variant_id}`);await refreshVariantArchive()}catch(error){toast(error.message,true)}}
async function loadArchivedVariant(variantId){try{pauseLab();while(labBusy)await new Promise(resolve=>setTimeout(resolve,10));const result=await labPost('/api/archive/load',{variant_id:variantId});loadedVariantId=variantId;$('#archiveCreationMethod').value='manual';$('#archiveParents').value=variantId;await setLab(result.lab);toast(result.warning||`Loaded ${variantId}; genome is pending until reset or seed`,Boolean(result.warning));if(result.warning)$('#treeValidationStatus').textContent=result.warning;if(!document.body.classList.contains('utility-window'))showPage('checkpoints')}catch(error){toast(error.message,true)}}
async function labLoop(generation){if(!labPlaying||generation!==labPlayGeneration)return;const[speed]=labSpeedChoice(),steps=speed>=1?Math.round(speed):1,started=performance.now(),advanced=await labAction('advance',{steps});if(!labPlaying||generation!==labPlayGeneration)return;const targetRate=Math.max(labDeviceRate*speed/5,.01),delay=advanced&&speed<5?Math.max(0,steps/targetRate*1000-(performance.now()-started)):advanced?0:10;labLoopTimer=setTimeout(()=>labLoop(generation),delay)}
function toggleLab(){if(labPlaying){pauseLab();return}labPlaying=true;const generation=++labPlayGeneration;$('#labPlay').textContent='Pause';labLoop(generation)}
function labPoint(event){const canvas=$('#labCanvas'),rect=canvas.getBoundingClientRect();return{row:Math.max(0,Math.min(canvas.height-1,Math.floor((event.clientY-rect.top)/rect.height*canvas.height))),column:Math.max(0,Math.min(canvas.width-1,Math.floor((event.clientX-rect.left)/rect.width*canvas.width)))}}
function pickVoxel(event){const canvas=$('#labCanvas'),rect=canvas.getBoundingClientRect(),px=(event.clientX-rect.left)/rect.width*canvas.width,py=(event.clientY-rect.top)/rect.height*canvas.height;for(let index=labPickFaces.length-1;index>=0;index--){const points=labPickFaces[index].points;let inside=false;for(let i=0,j=points.length-1;i<points.length;j=i++){const[xi,yi]=points[i],[xj,yj]=points[j];if((yi>py)!==(yj>py)&&px<(xj-xi)*(py-yi)/(yj-yi)+xi)inside=!inside}if(inside)return labPickFaces[index].voxel}return null}
function labEditPayload(event){const radius=Number($('#labRadius').value);if(labVoxelMode()){const voxel=pickVoxel(event);return voxel&&{view:'slice',layer:voxel[0],row:voxel[1],column:voxel[2],radius}}return{...labPoint(event),view:labView(),layer:labLayer(),radius}}
function labRotating(){return labVoxelMode()&&$('#labTool').value==='rotate'}
function voxelHelp(){return $('#labTool').value==='rotate'?'Drag to rotate (or use the arrow keys) · scroll or press +/− to zoom · choose Damage / erase to cut the tree.':'Click or drag on the tree to cut it · double-click to plant a seed · choose Rotate view to turn it.'}
function syncLabTool(){const tool=$('#labTool').value;$('#labToolHint').textContent=tool==='rotate'?'Drag to rotate, scroll to zoom. Choose Damage / erase to cut the tree.':tool==='seed'?(labView()==='voxels'?'Click a voxel to plant a seed there. Use a slice view to plant in empty space.':'Click to plant a seed.'):(labView()==='voxels'?'Click or drag on the tree to cut it; double-click to plant a seed.':'Click or drag to damage; double-click to plant a seed.');$('#labCanvas').classList.toggle('edit-mode',tool!=='rotate');if(labVoxelMode()&&labSource()==='organism')$('.lab-help').textContent=voxelHelp()}
async function editLab(payload,forceSeed=false,wait=true){if(!lab||!labEditableSource())return;if(!payload){if(forceSeed||$('#labTool').value==='seed')toast('Click on a voxel, or use a slice view to plant in empty space.',true);return}await labAction(forceSeed?'seed':$('#labTool').value,payload,wait)}
function renderWithLogScroll(container,html){
    const top=container.scrollTop,left=container.scrollLeft;
    const positions=new Map(Array.from(container.querySelectorAll('[data-log-key]'),log=>[log.dataset.logKey,{top:log.scrollTop,left:log.scrollLeft,following:log.clientHeight>0&&log.scrollHeight-log.clientHeight-log.scrollTop<=4}]));
    container.innerHTML=html;
    for(const log of container.querySelectorAll('[data-log-key]')){
        const previous=positions.get(log.dataset.logKey);
        log.scrollTop=!previous||previous.following?log.scrollHeight:previous.top;
        log.scrollLeft=previous?.left||0;
    }
    container.scrollTop=top;container.scrollLeft=left;
}
function renderPreservingDetails(container,html){
    // Polling re-renders these lists; keep any disclosure the reader opened.
    const open=new Set(Array.from(container.querySelectorAll('details[data-open-key]'),details=>details.open?details.dataset.openKey:null).filter(Boolean));
    const decode=value=>value.replace(/&(amp|lt|gt|quot|#39);/g,(match,name)=>({amp:'&',lt:'<',gt:'>',quot:'"','#39':"'"}[name]));
    html=html.replace(/<details data-open-key="([^"]*)"/g,(tag,key)=>open.has(decode(key))?`<details open data-open-key="${key}"`:tag);
    renderWithLogScroll(container,html);
}
function showRun(name){selectedRun=name;const r=state.runs.find(r=>r.name===name);if(!r)return;$('#resultTitle').textContent=r.name;$('#resultKind').innerHTML=stageTag(r.kind||'experiments');$('#resultDate').textContent=new Date(r.updated).toLocaleString();let html=`<div class="actions result-actions">${r.lab_ready?`<button type="button" class="btn primary" data-open-lab="${esc(r.name)}">Open in View Checkpoints</button>`:'<p class="hint">This run has not saved a checkpoint yet, so it can’t be opened in the viewer.</p>'}</div>`;html+=r.media.length?`<div class="gallery">${r.media.map(m=>`<figure class="media"><img src="${m.url}" alt="${esc(m.name)} visualization" loading="lazy"><figcaption>${esc(m.name)}</figcaption></figure>`).join('')}</div>`:'<div class="empty">This run has no saved images yet.</div>';if(r.metrics.length)html+=`<details data-open-key="run-metrics" class="more"><summary>Metrics tables <small>${r.metrics.length} file${r.metrics.length===1?'':'s'}</small></summary><div class="more-body">${r.metrics.map(metric=>`<div class="table-wrap"><table><caption>${esc(metric.name)}</caption><thead><tr>${metric.columns.map(c=>`<th scope="col">${esc(c)}</th>`).join('')}</tr></thead><tbody>${metric.rows.map(row=>`<tr>${metric.columns.map(c=>`<td>${esc(row[c])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`).join('')}</div></details>`;if(r.logs)html+=`<details data-open-key="run-log" class="more"><summary>Training log</summary><div class="more-body"><pre data-log-key="run:${esc(r.name)}">${esc(r.logs)}</pre></div></details>`;renderPreservingDetails($('#resultBody'),html);document.querySelectorAll('[data-open-lab]').forEach(button=>button.onclick=()=>openLab(button.dataset.openLab));followLogOnOpen($('#resultBody'));runs()}
async function refresh(){try{const first=!state.configs.length;state=await api('/api/state');await loadTreeSchema();if(!$('#archiveFamily').dataset.ready){$('#archiveFamily').dataset.ready='1';$('#archiveFamily').innerHTML='<option value="">All families</option>'+treeSchema.families.map(name=>`<option value="${esc(name)}">${esc(prettyName(name))}</option>`).join('');refreshVariantArchive()}const h=state.hardware||{};$('#deviceStatus').textContent=h.cuda_available?`GPU · ${h.cuda_name}`:h.mps_available?'GPU · Apple Metal':`Auto · ${h.auto_device||'CPU'}`;for(const select of [$('#device'),$('#labDevice'),$('#evaluationDevice')]){select.querySelector('option[value="cuda"]').disabled=!h.cuda_available;select.querySelector('option[value="mps"]').disabled=!h.mps_available;}if(selectedRun&&!state.runs.some(r=>r.name===selectedRun))selectedRun=null;configs(first);syncDependencyCheckpoints();syncEvaluationRuns();syncLabRuns();runs();if(state.lab&&(!lab||state.lab.run!==lab.run||state.lab.frame_version!==lab.frame_version))await setLab(state.lab);if(selectedRun)showRun(selectedRun)}catch(e){toast(e.message,true)}}
async function launch(){try{const hidden=$('#hiddenLayers');if(hidden&&!hidden.reportValidity())return;const job=await api('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,config:$('#configSelect').value,content:$('#editor').value,run_name:$('#runName').value,device:$('#device').value,live_preview:$('#livePreview').checked})});toast(`Started ${job.run_name}`);$('#runName').value='';await refresh()}catch(e){toast(e.message,true)}}async function stopJob(id){try{await api('/api/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,job:id})});toast('Stop requested');await refresh()}catch(e){toast(e.message,true)}}
$('#labRun').onchange=syncLabCheckpoints;$('#treeApply').onclick=commitTreeDraft;$('#treeRandomize').onclick=randomizeTree;$('#treeMutate').onclick=mutateTree;$('#treeMutation').oninput=()=>$('#treeMutationValue').value=Number($('#treeMutation').value).toFixed(2);$('#treeStoreA').onclick=()=>storeTreeSlot('A');$('#treeStoreB').onclick=()=>storeTreeSlot('B');$('#treeInterpolation').oninput=()=>$('#treeInterpolationValue').value=Number($('#treeInterpolation').value).toFixed(2);$('#treeInterpolate').onclick=interpolateTree;$('#treeDownload').onclick=downloadTreeGenome;$('#treeLoad').onclick=()=>$('#treeJsonFile').click();$('#treeJsonFile').onchange=event=>{if(event.target.files[0])loadTreeGenomeFile(event.target.files[0])};$('#treeValidate').onclick=validateTreeCandidate;$('#treeArchive').onclick=saveVariant;$('#environmentApply').onclick=applyEnvironment;$('#environmentReset').onclick=()=>setEnvironmentDraft(lab?.environment||treeSchema?.default_environment,false);$('#archiveRefresh').onclick=refreshVariantArchive;for(const id of ['#archiveFamily','#archiveMethod','#archiveModelKind'])$(id).onchange=refreshVariantArchive;$('#archiveMinScore').onchange=refreshVariantArchive;loadTreeSchema().then(()=>{$('#archiveFamily').innerHTML='<option value="">All families</option>'+treeSchema.families.map(name=>`<option value="${esc(name)}">${esc(prettyName(name))}</option>`).join('');refreshVariantArchive()}).catch(error=>toast(error.message,true));
$('#configSelect').onchange=loadConfig;$('#dependencyCheckpoint').onchange=()=>setDependencyCheckpoint($('#dependencyCheckpoint').value);$('#specialistFamily').onchange=()=>setSpecialistFamily($('#specialistFamily').value);$('#geneFocus').onchange=()=>{setGeneFocus($('#geneFocus').value);syncFamilyCurriculum()};$('#familyCurriculum').onchange=()=>{setYamlText('family_curriculum',$('#familyCurriculum').value);if(!['variation','gene_transition'].includes($('#familyCurriculum').value))setGeneFocus('');syncDependencyCheckpoints()};$('#editor').onchange=()=>{renderSliders();syncDependencyCheckpoints()};$('#evaluationRun').onchange=syncEvaluationCheckpoints;$('#evaluationRunButton').onclick=evaluateCheckpoint;$('#reset').onclick=loadConfig;$('#launch').onclick=launch;$('#refresh').onclick=refresh;$('#search').oninput=runs;$('#labLoad').onclick=()=>openLab();$('#labDeleteCheckpoint').onclick=deleteLabCheckpoint;$('#labPlay').onclick=toggleLab;$('#labStep').onclick=()=>labControl('advance',{steps:1});$('#labReset').onclick=()=>labControl('reset');$('#labClear').onclick=()=>labControl('clear');$('#labView').onchange=()=>{if(labView()==='voxels')$('#labTool').value='rotate';syncLabLayer(true);drawLab()};$('#labTool').onchange=syncLabTool;$('#labLayer').oninput=()=>{$('#labLayerValue').value=$('#labLayer').value;drawLab()};$('#labSpeed').oninput=()=>{syncLabSpeed();if(labPlaying){const generation=++labPlayGeneration;clearTimeout(labLoopTimer);labLoopTimer=setTimeout(()=>labLoop(generation),labBusy?10:0)}};$('#labRadius').oninput=()=>$('#labRadiusValue').value=$('#labRadius').value;const labCanvas=$('#labCanvas');labCanvas.onpointerdown=event=>{if(event.button!==0||!lab)return;labCanvas.setPointerCapture(event.pointerId);if(labRotating()){labOrbiting=true;labLastX=event.clientX;labLastY=event.clientY;return}labEditing=true;labMoved=false};labCanvas.onpointermove=event=>{if(labOrbiting){labYaw+=(event.clientX-labLastX)*.012;labPitch=Math.max(-1.45,Math.min(1.45,labPitch+(event.clientY-labLastY)*.012));labLastX=event.clientX;labLastY=event.clientY;renderVoxels();return}if(labEditing&&$('#labTool').value==='erase'){labMoved=true;clearTimeout(labClickTimer);editLab(labEditPayload(event),false,false)}};labCanvas.onpointerup=event=>{if(labOrbiting){labOrbiting=false;return}if(!labEditing)return;labEditing=false;const payload=labEditPayload(event);if(labMoved){if(payload)labAction('erase',payload,true);return}if($('#labTool').value==='seed')editLab(payload);else{clearTimeout(labClickTimer);labClickTimer=setTimeout(()=>editLab(payload),450)}};labCanvas.onpointercancel=()=>{labEditing=false;labOrbiting=false};labCanvas.ondblclick=event=>{if(labRotating())return;event.preventDefault();clearTimeout(labClickTimer);editLab(labEditPayload(event),true)};labCanvas.onwheel=event=>{if(!labVoxelMode())return;event.preventDefault();labZoom=Math.max(.5,Math.min(3,labZoom*Math.exp(-event.deltaY*.001)));renderVoxels()};labCanvas.oncontextmenu=event=>event.preventDefault();window.addEventListener('resize',()=>{if(labVoxelMode())renderVoxels()});refresh();setInterval(()=>{if(state.jobs.some(j=>['running','paused'].includes(j.status)))refresh()},2000);
document.querySelectorAll('.nav button[data-page]').forEach(button=>button.onclick=()=>{showPage(button.dataset.page);scrollTo({top:0})});document.querySelectorAll('[data-goto]').forEach(button=>button.onclick=()=>{showPage(button.dataset.goto);scrollTo({top:0})});$('#menuToggle').onclick=()=>setMenu(!$('.side').classList.contains('menu-open'));document.addEventListener('keydown',event=>{if(event.key==='Escape'&&$('.side').classList.contains('menu-open')){setMenu(false);$('#menuToggle').focus()}});$('#openTreeGenomeWindow').onclick=()=>openUtilityWindow('genome');$('#openEnvironmentWindow').onclick=()=>openUtilityWindow('environment-lab');labCanvas.addEventListener('pointermove',()=>{if(labOrbiting)renderTargetVoxels()});labCanvas.addEventListener('wheel',renderTargetVoxels);window.addEventListener('resize',renderTargetVoxels);setInterval(()=>{if((lab||state.lab)&&!state.jobs.some(job=>['running','paused'].includes(job.status)))refresh()},2000);
labCanvas.addEventListener('keydown',event=>{if(!labVoxelMode())return;const turn={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,-.12],ArrowDown:[0,.12]}[event.key];if(turn){labYaw+=turn[0];labPitch=Math.max(-1.45,Math.min(1.45,labPitch+turn[1]))}else if(event.key==='+'||event.key==='=')labZoom=Math.min(3,labZoom*1.15);else if(event.key==='-'||event.key==='_')labZoom=Math.max(.5,labZoom/1.15);else return;event.preventDefault();renderVoxels();renderTargetVoxels()});

function trainingStats(progress){
  if(!progress)return '';
  const rate=progress.iterations_per_second;
  return `<div class="lab-stats" style="grid-template-columns:repeat(3,minmax(0,1fr))"><div class="lab-stat"><b>${Number(progress.iteration).toLocaleString()}</b><small>iteration</small></div><div class="lab-stat" title="Completed training iterations per second over the last ~30 seconds, including validation pauses. Measuring starts when the dashboard connects."><b>${rate==null?'Measuring…':Number(rate).toFixed(2)}</b><small>iterations/second</small></div><div class="lab-stat" title="Mean loss over the latest 200 completed training iterations, or all available iterations until 200 finish."><b>${Number(progress.average_loss).toFixed(4)}</b><small>average loss · last ${Math.min(200,progress.completed_iterations)}</small></div></div>`;
}
function jobs(){const running=state.jobs.filter(job=>job.status==='running'),paused=state.jobs.filter(job=>job.status==='paused'),runNames=new Set(state.runs.map(run=>run.name)),labels={running:'Running',paused:'Paused',complete:'Done',failed:'Failed',stopped:'Stopped',ended:'Ended'},counter=$('#jobCount');counter.textContent=`${running.length} active jobs${paused.length?` · ${paused.length} paused`:''}`;counter.className=running.length?'busy':'';return state.jobs.map(job=>{const run=state.runs.find(item=>item.name===job.run_name),config=(state.configs||[]).find(item=>item.name===job.config),stage=run?.kind||config?.kind,canShowStats=runNames.has(job.run_name),active=['running','paused'].includes(job.status),actions=`${canShowStats?`<button type="button" class="btn small ghost" data-job-stats="${esc(job.run_name)}">Details</button>`:''}${active?`<button type="button" class="btn small ghost" data-${job.status==='paused'?'resume':'pause'}-job="${esc(job.id)}">${job.status==='paused'?'Resume':'Pause'}</button><button type="button" class="btn small danger" data-stop-job="${esc(job.id)}">Stop</button>`:`<button type="button" class="btn small danger" data-delete-job="${esc(job.id)}">Delete job</button>`}`;return`<article class="job" data-status="${esc(job.status)}"><div class="job-row"><div class="job-title"><b>${esc(job.run_name)}</b><span class="state ${esc(job.status)}">${esc(labels[job.status]||job.status)}</span>${stage?stageTag(stage,job.config==='full_experiment.yaml'?'Full pipeline':''):''}</div><div class="actions">${actions}</div></div>${trainingStats(job.progress)}${job.live?`<figure class="live-view"><img src="${esc(job.live.url)}" alt="Live organism state for ${esc(job.run_name)}"><figcaption>${esc(liveLabel(job.live))}</figcaption></figure>`:''}<details data-open-key="job-log:${esc(job.id)}" class="more"><summary>Log</summary><div class="more-body"><pre data-log-key="job:${esc(job.id)}" aria-label="Log for ${esc(job.run_name)}">${esc(job.log||'Waiting for output…')}</pre></div></details></article>`}).join('')}
async function deleteRun(name){if(!confirm(`Permanently delete run "${name}" and all of its checkpoints, metrics, and images?`))return;try{await api('/api/run/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,run:name})});if(selectedRun===name){selectedRun=null;$('#resultTitle').textContent='Select a run';$('#resultKind').innerHTML='';$('#resultDate').textContent='';$('#resultBody').innerHTML='<div class="empty">Run deleted.</div>'}toast(`Deleted ${name}`);await refresh()}catch(error){toast(error.message,true)}}
async function pauseJob(id,paused){try{await api(paused?'/api/pause':'/api/resume',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,job:id})});toast(paused?'Job paused in memory':'Job resumed');await refresh()}catch(error){toast(error.message,true)}}
async function deleteJob(id){if(!confirm('Delete this completed job record and its dashboard log? The run itself will remain.'))return;try{await api('/api/job/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:TOKEN,job:id})});toast('Deleted job record');await refresh()}catch(error){toast(error.message,true)}}
function revealResults(){const panel=$('#resultsPanel');if(panel&&panel.getBoundingClientRect().top>innerHeight-96)panel.scrollIntoView({block:'start',behavior:matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth'})}
function bindRunControls(){document.querySelectorAll('[data-run-card]').forEach(card=>card.onclick=()=>{showRun(card.dataset.runCard);revealResults()});document.querySelectorAll('[data-run-preset]').forEach(details=>details.onclick=event=>event.stopPropagation());document.querySelectorAll('[data-run-delete]').forEach(button=>button.onclick=event=>{event.stopPropagation();deleteRun(button.dataset.runDelete)});document.querySelectorAll('[data-job-stats]').forEach(button=>button.onclick=()=>{showRun(button.dataset.jobStats);revealResults()});document.querySelectorAll('[data-pause-job]').forEach(button=>button.onclick=()=>pauseJob(button.dataset.pauseJob,true));document.querySelectorAll('[data-resume-job]').forEach(button=>button.onclick=()=>pauseJob(button.dataset.resumeJob,false));document.querySelectorAll('[data-stop-job]').forEach(button=>button.onclick=()=>stopJob(button.dataset.stopJob));document.querySelectorAll('[data-delete-job]').forEach(button=>button.onclick=()=>deleteJob(button.dataset.deleteJob));followLogOnOpen($('#runList'))}
function runs(){const query=$('#search').value.toLowerCase(),items=state.runs.filter(run=>matchesArea(run)&&run.name.toLowerCase().includes(query)),jobHtml=jobs();$('#runCount').textContent=`${state.runs.length} saved runs`;const cards=items.map(run=>{const settings=Object.entries(run.settings||{}).map(([key,value])=>`<dt>${esc(prettyName(key))}</dt><dd>${esc(Array.isArray(value)?value.join(' – '):value&&typeof value==='object'?Object.entries(value).map(([name,item])=>`${prettyName(name)}: ${item&&typeof item==='object'?JSON.stringify(item):item}`).join(', '):value)}</dd>`).join('')||'<dd>Saved configuration is unavailable.</dd>',current=selectedRun===run.name;return`<article class="run-row${current?' active':''}" data-stage="${esc(run.kind||'experiments')}"><button type="button" class="run-open" data-run-card="${esc(run.name)}"${current?' aria-current="true"':''}><span class="run-name">${esc(run.name).replaceAll('_','_<wbr>')}</span><span class="run-meta">${stageTag(run.kind||'experiments')}<span class="ckpt${run.lab_ready?' ok':''}">${run.lab_ready?'Checkpoint':'No checkpoint'}</span></span></button><details data-open-key="run:${esc(run.name)}" class="run-preset" data-run-preset><summary title="Settings and actions"><span aria-hidden="true">⋯</span><span class="sr-only">Settings and actions for ${esc(run.name)}</span></summary><div class="run-preset-body"><b>${esc(run.preset||'Saved configuration')}</b><p class="quiet">${run.media.length} image${run.media.length===1?'':'s'}</p><dl>${settings}</dl><button type="button" class="btn small danger" data-run-delete="${esc(run.name)}">Delete run…</button></div></details></article>`}).join('');renderPreservingDetails($('#runList'),(jobHtml?`<h3 class="list-label">Jobs</h3>${jobHtml}`:'')+(items.length?`${jobHtml?'<h3 class="list-label">Saved runs</h3>':''}${cards}`:`<div class="empty">${query?'No runs match this filter.':'No runs for this step yet. Launch one with the form.'}</div>`));bindRunControls()}
function followLogOnOpen(container){for(const summary of container.querySelectorAll('details[data-open-key] > summary')){const details=summary.parentElement,log=details.querySelector(':scope > .more-body > pre[data-log-key]');if(log)summary.onclick=()=>requestAnimationFrame(()=>{if(details.open)log.scrollTop=log.scrollHeight})}}
function helpTip(id,label,text){return`<button type="button" class="help" aria-label="About ${esc(label)}" aria-describedby="${id}" aria-controls="${id}" aria-expanded="false">?</button><span class="tip-text" role="tooltip" id="${id}">${text}</span>`}
let tipButton=null,tipPinned=false;
function tipFor(button){return document.getElementById(button.getAttribute('aria-controls'))}
function placeTip(button,tip){const box=button.getBoundingClientRect(),gutter=16;tip.style.left='0px';tip.style.top='0px';const width=tip.offsetWidth,height=tip.offsetHeight,left=Math.max(gutter,Math.min(box.left+box.width/2-width/2,innerWidth-gutter-width));let top=box.bottom+8;if(top+height>innerHeight-gutter&&box.top-8-height>=gutter)top=box.top-8-height;tip.style.left=`${Math.round(left)}px`;tip.style.top=`${Math.round(top)}px`}
function closeTip(){if(!tipButton)return;tipFor(tipButton)?.classList.remove('open');tipButton.setAttribute('aria-expanded','false');tipButton=null;tipPinned=false}
function openTip(button,pin=false){if(tipButton!==button)closeTip();const tip=tipFor(button);if(!tip||!tip.textContent.trim())return;tip.classList.add('open');button.setAttribute('aria-expanded','true');tipButton=button;tipPinned=tipPinned||pin;placeTip(button,tip)}
function setupTips(){const helpOf=target=>target?.closest?.('.help'),insideTip=target=>Boolean(target?.closest?.('.tip-text.open'));document.addEventListener('pointerover',event=>{const button=helpOf(event.target);if(button&&event.pointerType==='mouse')openTip(button)});document.addEventListener('pointerout',event=>{if(!tipButton||tipPinned||event.pointerType!=='mouse'||document.activeElement===tipButton)return;const from=event.target,to=event.relatedTarget;if((helpOf(from)===tipButton||insideTip(from))&&helpOf(to)!==tipButton&&!insideTip(to))closeTip()});document.addEventListener('focusin',event=>{const button=helpOf(event.target);if(button)openTip(button);else if(tipButton&&!insideTip(event.target))closeTip()});document.addEventListener('focusout',event=>{if(event.target===tipButton&&!tipPinned)closeTip()});document.addEventListener('click',event=>{const button=helpOf(event.target);if(!button)return;event.preventDefault();if(button===tipButton&&tipPinned)closeTip();else openTip(button,true)});document.addEventListener('pointerdown',event=>{if(tipButton&&!helpOf(event.target)&&!insideTip(event.target))closeTip()});document.addEventListener('keydown',event=>{if(event.key==='Escape'&&tipButton){event.stopPropagation();closeTip()}},true);const follow=()=>{if(!tipButton)return;if(!tipButton.isConnected||!tipButton.offsetParent)closeTip();else placeTip(tipButton,tipFor(tipButton))};addEventListener('scroll',follow,true);addEventListener('resize',follow)}
setupTips();
setupWorkspace();
</script></body></html>'''


def create_server(project_root: Path, host: str = "127.0.0.1", port: int = 8765) -> DashboardServer:
    return DashboardServer((host, port), project_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local MorphoVoxel dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", dest="open_browser")
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[1]
    server = create_server(project_root, args.host, args.port)
    url = f"http://{args.host}:{server.server_port}"
    print(f"MorphoVoxel dashboard: {url}")
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("Warning: this local control panel has no authentication.")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
