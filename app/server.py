#!/usr/bin/env python3
"""AI Generation Studio - isolated, standard-library control plane."""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
import ipaddress
import json
import mimetypes
import os
import queue
import re
import signal
import sqlite3
import ssl
import subprocess
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, unquote

APP_DIR = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("STUDIO_ROOT", "/srv/ai/generation/studio_panel"))
CONFIG_PATH = Path(os.environ.get("STUDIO_CONFIG", str(ROOT / "config.json")))
BASE = Path("/srv/ai/generation")
OUTPUTS = {
    "image": BASE / "outputs/hidream",
    "video": BASE / "outputs/kandinsky",
}
UPLOADS = ROOT / "uploads"
LOGS = ROOT / "logs"
DB_PATH = ROOT / "data/studio.sqlite3"
MAINTENANCE_LOCK = ROOT / "maintenance.lock"
GPU1_UUID = "GPU-fb67943c-2af5-b05d-2781-ddb5cf4ab5d0"
GPU0_UUID = "GPU-ebe0b8bf-6cc8-81f6-3354-1a47bdf295e7"
MAX_BODY = 100 * 1024 * 1024
MAX_FILE = 64 * 1024 * 1024
API_VERSION = "1.5"
SERVER_VERSION = "1.5"
PINNED_TARGETS = {
    "image": {"engine": "hidream", "model_id": "HiDream-O1-Image", "revision": "0b0901d99f200389e138c61946af1185f5f49a13", "backend": "hidream", "operations": {"text_to_image", "image_edit"}},
    "video": {"engine": "kandinsky", "model_id": "Kandinsky-6.0-Lite-distill-5s-Diffusers", "revision": "4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81", "operations": {"t2av", "i2av", "first_last", "a2v", "v2a"}},
}


def validate_execution_target(target: dict, mode: str) -> dict:
    if not isinstance(target, dict):
        raise ValueError("execution_target باید یک شیء باشد")
    required = {"engine", "model_id", "revision", "operation_id", "backend"}
    if set(target) != required or any(not isinstance(target.get(k), str) or not target[k] for k in required):
        raise ValueError("execution_target باید engine, model_id, revision, operation_id و backend مشخص کند")
    pinned = PINNED_TARGETS.get(mode)
    if not pinned or any(target[k] != pinned[k] for k in ("engine", "model_id", "revision")):
        raise ValueError("هدف اجرا با Runtime پین‌شده سازگار نیست")
    if target["operation_id"] not in pinned["operations"]:
        raise ValueError("operation_id پشتیبانی نمی‌شود")
    backend = ("diffusers" if target["operation_id"] in ("t2av", "i2av") else "native") if mode == "video" else "hidream"
    if target["backend"] != backend:
        raise ValueError("execution backend با operation پین‌شده سازگار نیست")
    return dict(target)


def identity_verification(expected: dict, actual: dict | None) -> bool:
    fields = ("engine", "model_id", "revision", "operation_id", "backend")
    return bool(actual) and all(isinstance(actual.get(k), str) and actual[k] == expected.get(k) for k in fields)

for p in (UPLOADS, LOGS, DB_PATH.parent, BASE / "studio_panel/data/triton-cache", *OUTPUTS.values()):
    p.mkdir(parents=True, exist_ok=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def check_password(raw: str, encoded: str) -> bool:
    try:
        scheme, iterations, salt, expected = encoded.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac("sha256", raw.encode(), bytes.fromhex(salt), int(iterations)).hex()
        return hmac.compare_digest(candidate, expected)
    except Exception:
        return False


def gpu_snapshot() -> list[dict]:
    """Return independent GPU telemetry; unsupported NVIDIA fields stay unknown."""

    def optional_number(raw: str, integer: bool = False):
        token = raw.strip()
        if token.upper() in {
            "", "N/A", "[N/A]", "NOT SUPPORTED", "[NOT SUPPORTED]"
        }:
            return None
        try:
            number = float(token)
        except (TypeError, ValueError, OverflowError):
            return None
        if number != number or number in (float("inf"), float("-inf")):
            return None
        return int(number) if integer else number

    cmd = [
        "/usr/bin/nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,uuid,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=3, check=True
        )
        rows = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) < 9:
                continue

            index = optional_number(row[0], integer=True)
            if index is None:
                continue

            memory_used = optional_number(row[4], integer=True)
            memory_total = optional_number(row[5], integer=True)
            utilization = optional_number(row[6], integer=True)
            temperature = optional_number(row[7], integer=True)
            power = optional_number(row[8])

            rows.append({
                "index": index,
                "name": row[1].strip(),
                "pci_bus": row[2].strip(),
                "uuid": row[3].strip(),
                "memory_used_mib": memory_used,
                "memory_total_mib": memory_total,
                "utilization_pct": utilization,
                "temperature_c": temperature,
                "power_w": round(power, 1) if power is not None else None,
            })
        return rows
    except Exception as exc:
        return [{"error": type(exc).__name__}]


def ram_snapshot() -> dict:
    values = {}
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as f:
            for line in f:
                if ":" in line:
                    k, v = line.split(":", 1)
                    bits = v.strip().split()
                    if bits and bits[0].isdigit():
                        values[k] = int(bits[0])
        return {
            "total_mib": round(values.get("MemTotal", 0) / 1024),
            "available_mib": round(values.get("MemAvailable", 0) / 1024),
            "used_mib": round((values.get("MemTotal", 0) - values.get("MemAvailable", 0)) / 1024),
            "swap_used_mib": round((values.get("SwapTotal", 0) - values.get("SwapFree", 0)) / 1024),
        }
    except Exception:
        return {}


class MaintenanceModeError(RuntimeError):
    """The Studio API is temporarily read-only during a safe maintenance window."""


class IdempotencyConflict(ValueError):
    """An idempotency key was already used for a different request."""


class Database:
    def __init__(self):
        self.lock = threading.Lock()
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0, phase TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL DEFAULT '', params TEXT NOT NULL DEFAULT '{}',
                output_path TEXT, error TEXT, created_at TEXT NOT NULL,
                started_at TEXT, completed_at TEXT, elapsed_seconds REAL,
                execution_target TEXT, runtime_identity TEXT, identity_verified INTEGER,
                idempotency_key TEXT, request_hash TEXT, request_json TEXT,
                execution_receipt TEXT
            )""")
            columns = {row[1] for row in db.execute("PRAGMA table_info(jobs)")}
            for name, kind in (("execution_target", "TEXT"), ("runtime_identity", "TEXT"), ("identity_verified", "INTEGER"), ("idempotency_key", "TEXT"), ("request_hash", "TEXT"), ("request_json", "TEXT"), ("execution_receipt", "TEXT")):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} {kind}")
            db.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC)")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idempotency_key ON jobs(idempotency_key) WHERE idempotency_key IS NOT NULL")
            # A queued row with its durable request can be re-enqueued by the
            # manager. Older queued rows lack that request and cannot be replayed.
            db.execute("UPDATE jobs SET status='interrupted', phase='سرور پیش از پایان درخواست متوقف شد', completed_at=? WHERE status IN ('loading','running','switching') OR (status='queued' AND request_json IS NULL)", (utc_now(),))

    def connect(self):
        db = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
        db.row_factory = sqlite3.Row
        return db

    def insert_job(self, job: dict):
        with self.lock, self.connect() as db:
            db.execute("INSERT INTO jobs(id,mode,status,progress,phase,prompt,params,created_at,execution_target) VALUES(?,?,?,?,?,?,?,?,?)",
                       (job["id"], job["mode"], job["status"], job["progress"], job["phase"], job["prompt"], json.dumps(job["params"], ensure_ascii=False), job["created_at"], json.dumps(job["execution_target"], ensure_ascii=False)))

    def find_idempotent_job(self, key: str, request_hash: str):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
        if not row:
            return None
        existing = self.row_to_dict(row)
        if existing.get("request_hash") != request_hash:
            raise IdempotencyConflict("Idempotency-Key was already used for a different request")
        return existing

    def insert_idempotent_job(self, job: dict, key: str, request_hash: str, request: dict):
        """Atomically bind a key to one canonical request and persist its Job."""
        receipt = job.get("execution_receipt")
        if not isinstance(receipt, dict):
            target = job["execution_target"]
            receipt = {
                "schema_version": 1,
                "provider_job_id": job["id"],
                "execution_target": target,
                "operation_id": target["operation_id"],
                "status": "queued",
                "dispatched_at": None,
                "terminal_at": None,
                "worker": {"instance_id": None, "pid": None, "started_at": None,
                           "heartbeat_at": None, "alive": False},
            }
            job["execution_receipt"] = receipt
        db = self.connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
            if existing:
                db.commit()
                row = self.row_to_dict(existing)
                if row.get("request_hash") != request_hash:
                    raise IdempotencyConflict("Idempotency-Key was already used for a different request")
                return False, row
            db.execute(
                "INSERT INTO jobs(id,mode,status,progress,phase,prompt,params,created_at,execution_target,idempotency_key,request_hash,request_json,execution_receipt) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (job["id"], job["mode"], job["status"], job["progress"], job["phase"], job["prompt"],
                 json.dumps(job["params"], ensure_ascii=False), job["created_at"],
                 json.dumps(job["execution_target"], ensure_ascii=False), key, request_hash,
                 json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                 json.dumps(job["execution_receipt"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))),
            )
            db.commit()
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()
            return True, self.row_to_dict(row)
        except sqlite3.IntegrityError:
            db.rollback()
            # The unique index is the final arbiter across separate managers.
            with self.connect() as lookup:
                row = lookup.execute("SELECT * FROM jobs WHERE idempotency_key=?", (key,)).fetchone()
            if not row:
                raise
            existing = self.row_to_dict(row)
            if existing.get("request_hash") != request_hash:
                raise IdempotencyConflict("Idempotency-Key was already used for a different request")
            return False, existing
        finally:
            db.close()

    def recoverable_queued_jobs(self):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM jobs WHERE status='queued' AND request_json IS NOT NULL ORDER BY created_at,id").fetchall()
        return [self.row_to_dict(row) for row in rows]

    def update_job(self, job_id: str, **fields):
        if not fields:
            return
        allowed = {"status", "progress", "phase", "output_path", "error", "started_at", "completed_at", "elapsed_seconds", "params", "runtime_identity", "identity_verified", "execution_receipt"}
        values = {k: (json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if k in ("params", "runtime_identity", "execution_receipt") else v) for k, v in fields.items() if k in allowed}
        if not values:
            return
        sql = ",".join(f"{k}=?" for k in values)
        with self.lock, self.connect() as db:
            db.execute(f"UPDATE jobs SET {sql} WHERE id=?", (*values.values(), job_id))

    def get_job(self, job_id: str):
        with self.lock, self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self.row_to_dict(row) if row else None

    def list_jobs(self, limit=30):
        with self.lock, self.connect() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self.row_to_dict(r) for r in rows]

    @staticmethod
    def row_to_dict(row):
        d = dict(row)
        for key, fallback in (("params", {}), ("execution_target", None), ("runtime_identity", None), ("request_json", None), ("execution_receipt", None)):
            try:
                d[key] = json.loads(d.get(key)) if d.get(key) else fallback
            except Exception:
                d[key] = fallback
        d["identity_verified"] = d.get("identity_verified") is True or d.get("identity_verified") == 1
        return d


class WorkerHandle:
    def __init__(self, mode: str, on_event):
        self.mode = mode
        self.instance_id = uuid.uuid4().hex
        self.started_at = utc_now()
        self.on_event = on_event
        self.process = None
        self.ready = threading.Event()
        self.ready_error = None
        self.write_lock = threading.Lock()
        self.log_path = LOGS / f"worker-{mode}-{int(time.time())}.log"
        self.log_file = open(self.log_path, "a", encoding="utf-8", buffering=1)
        env = os.environ.copy()
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": "1",
            "HF_HOME": str(BASE / "cache/huggingface"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONUNBUFFERED": "1",
            "STUDIO_WORKER_INSTANCE_ID": self.instance_id,
        })
        python = BASE / "venv" / ("hidream" if mode == "image" else "kandinsky") / "bin/python"
        if not python.is_file():
            raise RuntimeError(f"محیط Python مدل {mode} پیدا نشد: {python}")
        self.process = subprocess.Popen(
            [str(python), "-u", str(APP_DIR / "worker.py"), mode],
            cwd=str(APP_DIR), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        try:
            for line in self.process.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except Exception:
                    self.log_file.write("[protocol] " + line + "\n")
                    continue
                if event.get("type") in ("ready", "load_failed"):
                    self.ready_error = event.get("error") if event.get("type") == "load_failed" else None
                    self.ready.set()
                self.on_event(self, event)
        except Exception as exc:
            self.log_file.write(f"[stdout-reader] {exc}\n")
        finally:
            self.ready.set()
            self.on_event(self, {"type": "process_exit", "returncode": self.process.poll() if self.process else None})

    def _read_stderr(self):
        try:
            for line in self.process.stderr:
                self.log_file.write(line)
        except Exception as exc:
            self.log_file.write(f"[stderr-reader] {exc}\n")

    def send(self, payload: dict):
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("فرایند مدل فعال نیست")
        with self.write_lock:
            self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.process.stdin.flush()

    def stop(self, timeout=45):
        if not self.process:
            return
        if self.process.poll() is None:
            try:
                self.send({"type": "shutdown"})
                self.process.wait(timeout=timeout)
            except Exception:
                self.process.terminate()
                try:
                    self.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        try:
            self.log_file.close()
        except Exception:
            pass


class StudioManager:
    def __init__(self):
        self.db = Database()
        self.lock = threading.RLock()
        self.cv = threading.Condition(self.lock)
        self.task_queue = queue.Queue()
        self.worker: WorkerHandle | None = None
        self.loaded_mode = None
        self.model_state = "unloaded"
        self.model_detail = "مدلی هنوز بارگذاری نشده است"
        self.selected_mode = "image"
        self.active_job_id = None
        self.active_done = None
        self.active_cancel_requested = False
        self.jobs_cache = {}
        self.loaded_model_attestation = {"schema_version": 1, "state": "unloaded", "failure_reasons": []}
        self.last_error = None
        self.switch_revision = 0
        self._stop = False
        self._mark_recovered_dispatches_ambiguous()
        self._recover_persisted_jobs()
        self._thread = threading.Thread(target=self._coordinator, daemon=True)
        self._thread.start()

    def _recover_persisted_jobs(self):
        """Rebuild the in-memory queue from durable queued requests after restart."""
        for stored in self.db.recoverable_queued_jobs():
            request = stored.get("request_json")
            if not isinstance(request, dict):
                continue
            job = {**stored, "request": request, "done": threading.Event()}
            self.jobs_cache[stored["id"]] = job
            self.task_queue.put({"kind": "job", "job_id": stored["id"]})

    def _mark_recovered_dispatches_ambiguous(self):
        """Never requeue a Job whose persisted receipt says dispatch already began."""
        for stored in self.db.list_jobs(10000):
            receipt = stored.get("execution_receipt")
            if not isinstance(receipt, dict) or not receipt.get("dispatched_at"):
                continue
            if stored.get("status") not in {"loading", "running", "switching", "interrupted"}:
                continue
            receipt = json.loads(json.dumps(receipt))
            receipt["status"] = "ambiguous"
            receipt.setdefault("worker", {})
            if not isinstance(receipt["worker"], dict):
                receipt["worker"] = {}
            receipt["worker"]["alive"] = False
            receipt["recovered_at"] = utc_now()
            self.db.update_job(stored["id"], execution_receipt=receipt)

    def _set_execution_receipt(
        self,
        job_id: str,
        status: str,
        *,
        worker: "WorkerHandle | None" = None,
        heartbeat_at: str | None = None,
        terminal: bool = False,
        job_updates: dict | None = None,
    ) -> dict | None:
        job = self.jobs_cache.get(job_id)
        if not job:
            job = self.db.get_job(job_id)
        if not job:
            return None
        job_updates = job_updates or {}
        job.update(job_updates)
        if not isinstance(job.get("execution_receipt"), dict):
            if job_updates:
                self.db.update_job(job_id, **job_updates)
            return None
        receipt = json.loads(json.dumps(job["execution_receipt"], ensure_ascii=False))
        receipt.setdefault("worker", {})
        if not isinstance(receipt["worker"], dict):
            receipt["worker"] = {}
        if receipt.get("provider_job_id") != job_id or receipt.get("execution_target") != job.get("execution_target"):
            receipt["status"] = "ambiguous"
            receipt["worker"]["alive"] = False
            receipt["error"] = "persisted execution receipt did not match its Job"
        else:
            dispatched = bool(receipt.get("dispatched_at"))
            worker_required = status in {"dispatching", "running", "succeeded", "ambiguous"}
            worker_required = worker_required or (
                status in {"failed", "cancelled"} and dispatched
            )
            if worker_required and (
                worker is None
                or not isinstance(worker.instance_id, str)
                or not re.fullmatch(r"[a-f0-9]{32}", worker.instance_id)
                or not worker.process
                or not isinstance(worker.process.pid, int)
                or worker.process.pid <= 0
            ):
                receipt["status"] = "ambiguous"
                receipt["worker"]["alive"] = False
                receipt["error"] = "required Worker receipt identity is unavailable"
                job["execution_receipt"] = receipt
                self.db.update_job(job_id, execution_receipt=receipt, **job_updates)
                return receipt
            terminal_statuses = {"succeeded", "failed", "cancelled", "ambiguous"}
            if receipt.get("status") not in terminal_statuses or status in terminal_statuses:
                receipt["status"] = status
            if worker is not None:
                receipt["worker"] = {
                    "instance_id": worker.instance_id,
                    "pid": worker.process.pid if worker.process else None,
                    "started_at": worker.started_at,
                    "heartbeat_at": heartbeat_at or receipt.get("worker", {}).get("heartbeat_at"),
                    "alive": bool(worker.process and worker.process.poll() is None),
                }
            elif heartbeat_at:
                receipt["worker"]["heartbeat_at"] = heartbeat_at
            if status == "dispatching" and receipt.get("dispatched_at") is None:
                receipt["dispatched_at"] = utc_now()
            if terminal and status in terminal_statuses:
                receipt["terminal_at"] = utc_now()
        job["execution_receipt"] = receipt
        self.db.update_job(job_id, execution_receipt=receipt, **job_updates)
        return receipt

    def get_execution_receipt(self, job_id: str):
        stored = self.db.get_job(job_id)
        if not stored:
            raise KeyError("درخواست پیدا نشد")
        receipt = stored.get("execution_receipt")
        if not isinstance(receipt, dict):
            raise RuntimeError("Execution receipt is unavailable")
        receipt = json.loads(json.dumps(receipt, ensure_ascii=False))
        worker_data = receipt.get("worker") or {}
        with self.lock:
            worker = getattr(self, "worker", None)
            worker_data["alive"] = bool(
                worker
                and worker.instance_id == worker_data.get("instance_id")
                and worker.process
                and worker.process.poll() is None
            )
        receipt["worker"] = worker_data
        return receipt

    def set_mode(self, mode: str):
        if MAINTENANCE_LOCK.exists():
            raise MaintenanceModeError("پنل موقتاً در حال نگهداری است؛ چند لحظه بعد دوباره تلاش کنید.")
        if mode not in ("image", "video"):
            raise ValueError("حالت نامعتبر است")
        with self.lock:
            if self.selected_mode == mode and self.model_state in ("loading", "ready") and self.loaded_mode == mode:
                return
            self.selected_mode = mode
            self.switch_revision += 1
            revision = self.switch_revision
            self.model_detail = "مدل انتخاب شد؛ تعویض پس از پایان کار جاری انجام می‌شود"
            self.task_queue.put({"kind": "switch", "mode": mode, "revision": revision})

    def submit(self, payload: dict, idempotency_key: str | None = None):
        if MAINTENANCE_LOCK.exists():
            raise MaintenanceModeError("پنل موقتاً در حال نگهداری است؛ درخواست جدید پذیرفته نمی‌شود.")
        if not isinstance(idempotency_key, str) or not re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", idempotency_key):
            raise ValueError("Idempotency-Key is required and must contain 1-128 safe ASCII characters")
        canonical_request = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        replay = self.db.find_idempotent_job(idempotency_key, request_hash)
        if replay:
            return {"job_id": replay["id"], "status": replay["status"], "idempotent_replay": True}
        requested_target = payload.get("execution_target")
        legacy_request = requested_target is None
        if legacy_request:
            mode = payload.get("mode")
        else:
            mode = next((name for name, spec in PINNED_TARGETS.items() if isinstance(requested_target, dict) and requested_target.get("engine") == spec["engine"]), None)
            if payload.get("mode") is not None and payload.get("mode") != mode:
                raise ValueError("mode با engine موجود در execution_target سازگار نیست")
        if mode not in ("image", "video"):
            raise ValueError("حالت تولید نامعتبر است")
        if legacy_request:
            with self.lock:
                if mode != self.selected_mode:
                    raise ValueError("حالت پنل تغییر کرده است؛ صفحه را تازه‌سازی کنید")

        params = payload.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError("تنظیمات درخواست نامعتبر است")
        generation_mode = str(params.get("generation_mode", "t2av")) if mode == "video" else None
        allowed_video_modes = {"t2av", "i2av", "first_last", "a2v", "v2a"}
        if mode == "video" and generation_mode not in allowed_video_modes:
            raise ValueError("نوع تولید ویدئو پشتیبانی نمی‌شود")
        if legacy_request:
            # Keep the old mode/params contract explicit; its operation comes from the same existing UI fields.
            operation_id = generation_mode if mode == "video" else ("image_edit" if payload.get("files") else "text_to_image")
            backend = (("diffusers" if operation_id in ("t2av", "i2av") else "native") if mode == "video" else "hidream")
            requested_target = {"engine": PINNED_TARGETS[mode]["engine"], "model_id": PINNED_TARGETS[mode]["model_id"], "revision": PINNED_TARGETS[mode]["revision"], "operation_id": operation_id, "backend": backend}
        target = validate_execution_target(requested_target, mode)
        expected_operation = generation_mode if mode == "video" else ("image_edit" if payload.get("files") else "text_to_image")
        if target["operation_id"] != expected_operation:
            raise ValueError("operation_id با پارامترهای همین درخواست سازگار نیست")

        job_id = uuid.uuid4().hex[:12]
        created = utc_now()
        output_dir = OUTPUTS[mode]
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".png" if mode == "image" else ".mp4"
        output_path = output_dir / f"studio-{mode}-{datetime.now().strftime('%Y%m%d-%H%M%S')}-{job_id}{suffix}"
        prepared = dict(payload)
        files = prepared.pop("files", [])
        if not isinstance(files, list):
            raise ValueError("فهرست فایل‌های ورودی نامعتبر است")

        role_rules = {
            "image_reference": ({".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}, 16 * 1024 * 1024),
            "start_image": ({".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}, 16 * 1024 * 1024),
            "end_image": ({".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}, 16 * 1024 * 1024),
            "audio_input": ({".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".flac": "audio/flac", ".ogg": "audio/ogg", ".aac": "audio/aac"}, 32 * 1024 * 1024),
            "video_input": ({".mp4": "video/mp4", ".mov": "video/quicktime", ".mkv": "video/x-matroska", ".webm": "video/webm"}, 64 * 1024 * 1024),
        }
        if mode == "image":
            allowed_roles = {"image_reference"}
            if len(files) > 6:
                raise ValueError("حداکثر ۶ تصویر مرجع برای HiDream مجاز است")
        else:
            allowed_roles = {
                "t2av": set(),
                "i2av": {"start_image"},
                "first_last": {"start_image", "end_image"},
                "a2v": {"audio_input"}, "v2a": {"video_input"},
            }[generation_mode]

        saved_files = []
        uploaded_by_role = {}
        try:
            for index, item in enumerate(files):
                if not isinstance(item, dict):
                    raise ValueError("اطلاعات یکی از فایل‌های ورودی نامعتبر است")
                name = Path(str(item.get("name", "upload"))).name
                ext = Path(name).suffix.lower()
                role = str(item.get("role") or ("image_reference" if mode == "image" else ""))
                if role not in allowed_roles:
                    raise ValueError(f"این فایل در حالت انتخاب‌شده مجاز نیست: {role or name}")
                if role in uploaded_by_role and not (mode == "image" and role == "image_reference"):
                    raise ValueError(f"فایل تکراری برای ورودی {role} انتخاب شده است")
                if role not in role_rules:
                    raise ValueError(f"نوع ورودی نامعتبر است: {role}")
                accepted, limit = role_rules[role]
                expected_mime = accepted.get(ext)
                mime = str(item.get("mime", "")).lower()
                allowed_mimes = {expected_mime, "application/octet-stream", ""}
                # Browsers may report common audio MIME aliases.
                if role == "audio_input":
                    allowed_mimes.update({"audio/x-wav", "audio/wave", "audio/mp3", "audio/x-flac"})
                if role == "video_input" and ext == ".mkv":
                    allowed_mimes.add("video/matroska")
                if expected_mime is None or mime not in allowed_mimes:
                    raise ValueError(f"فرمت فایل ورودی پشتیبانی نمی‌شود: {name}")
                try:
                    raw = base64.b64decode(item.get("data", ""), validate=True)
                except Exception as exc:
                    raise ValueError(f"داده فایل قابل خواندن نیست: {name}") from exc
                if not raw or len(raw) > limit:
                    raise ValueError(f"حجم فایل از حد مجاز این ورودی بیشتر است: {name}")

                # Validate actual media signatures, not just the filename/MIME.
                is_image = (
                    raw.startswith(b"\x89PNG\r\n\x1a\n") or raw.startswith(b"\xff\xd8\xff")
                    or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
                )
                is_audio = (
                    raw.startswith(b"RIFF") and raw[8:12] == b"WAVE"
                    or raw.startswith(b"fLaC") or raw.startswith(b"OggS")
                    or raw.startswith(b"ID3") or (len(raw) > 1 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0)
                    or (len(raw) > 12 and raw[4:8] == b"ftyp" and ext in (".m4a", ".aac"))
                )
                is_video = (
                    len(raw) > 12 and raw[4:8] == b"ftyp"
                    or raw.startswith(b"\x1a\x45\xdf\xa3")
                )
                valid = is_image if role in ("image_reference", "start_image", "end_image") else (is_audio if role == "audio_input" else is_video)
                if not valid:
                    raise ValueError(f"محتوای فایل با نوع انتخاب‌شده سازگار نیست: {name}")

                dest = UPLOADS / f"{job_id}-{role}-{index+1}{ext}"
                dest.write_bytes(raw)
                saved_files.append(str(dest))
                if mode == "image" and role == "image_reference":
                    uploaded_by_role.setdefault(role, []).append(str(dest))
                else:
                    uploaded_by_role[role] = str(dest)

            if mode == "video":
                missing_roles = allowed_roles - set(uploaded_by_role)
                if missing_roles:
                    raise ValueError("ورودی لازم انتخاب نشده است: " + ", ".join(sorted(missing_roles)))
                if generation_mode in ("t2av", "t2v") and uploaded_by_role:
                    raise ValueError("این حالت به فایل ورودی نیاز ندارد")
            image_refs = uploaded_by_role.get("image_reference", [])
            prepared["uploaded_paths"] = list(image_refs) if isinstance(image_refs, list) else ([image_refs] if image_refs else [])
            prepared["uploaded_files"] = uploaded_by_role
            prepared["output_path"] = str(output_path)
            job = {
                "id": job_id, "mode": mode, "status": "queued", "progress": 0,
                "phase": "در صف انتظار", "prompt": str(prepared.get("prompt", ""))[:1200],
                "params": {k: v for k, v in prepared.items() if k not in ("uploaded_paths", "uploaded_files", "output_path")},
                "created_at": created, "output_path": None, "error": None,
                "execution_target": target, "runtime_identity": None, "identity_verified": False,
                "execution_receipt": {
                    "schema_version": 1,
                    "provider_job_id": job_id,
                    "execution_target": target,
                    "operation_id": target["operation_id"],
                    "status": "queued",
                    "dispatched_at": None,
                    "terminal_at": None,
                    "worker": {"instance_id": None, "pid": None, "started_at": None,
                               "heartbeat_at": None, "alive": False},
                },
                "target_source": "legacy" if legacy_request else "explicit",
            }
            with self.lock:
                if MAINTENANCE_LOCK.exists():
                    raise MaintenanceModeError("پنل وارد حالت نگهداری شد؛ فایل‌های موقت پاک و درخواست ثبت نشد.")
                if legacy_request and mode != self.selected_mode:
                    raise ValueError("حالت تولید هنگام بارگذاری فایل تغییر کرد؛ دوباره درخواست را ثبت کنید")
                inserted, saved = self.db.insert_idempotent_job(job, idempotency_key, request_hash, prepared)
                if inserted:
                    self.jobs_cache[job_id] = {**job, "request": prepared, "done": threading.Event(), "idempotency_key": idempotency_key, "request_hash": request_hash}
                    self.task_queue.put({"kind": "job", "job_id": job_id})
                    return {"job_id": job_id, "status": "queued", "idempotent_replay": False}
                return {"job_id": saved["id"], "status": saved["status"], "idempotent_replay": True}
        except Exception:
            for raw_path in saved_files:
                try:
                    Path(raw_path).unlink(missing_ok=True)
                except OSError:
                    pass
            raise

    @staticmethod
    def _cleanup_job_uploads(job: dict | None):
        if not job:
            return
        request = job.get("request") or {}
        raw_paths = list(request.get("uploaded_paths") or [])
        for value in (request.get("uploaded_files") or {}).values():
            raw_paths.extend(value if isinstance(value, list) else [value])
        for raw_path in set(raw_paths):
            try:
                path = Path(raw_path).resolve()
                if path.parent == UPLOADS.resolve() and path.is_file():
                    path.unlink()
            except OSError:
                pass

    def cancel(self, job_id: str):
        with self.lock:
            job = self.jobs_cache.get(job_id)
            if self.active_job_id == job_id and job:
                self.active_cancel_requested = True
                if self.worker and self.worker.process.poll() is None:
                    try:
                        self.worker.process.send_signal(signal.SIGINT)
                    except Exception:
                        pass
                return "active_cancel_requested"
            if not job:
                stored = self.db.get_job(job_id)
                if not stored:
                    raise KeyError("درخواست پیدا نشد")
                if stored["status"] == "queued":
                    self.db.update_job(job_id, status="cancelled", phase="لغو شد", completed_at=utc_now())
                    return "queued_cancelled"
                raise ValueError("این درخواست دیگر قابل لغو نیست")
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["phase"] = "درخواست از صف لغو شد"
                self.db.update_job(job_id, status="cancelled", phase=job["phase"], completed_at=utc_now())
                self._set_execution_receipt(job_id, "cancelled", terminal=True)
                job["done"].set()
                self._cleanup_job_uploads(job)
                return "queued_cancelled"
            raise ValueError("درخواست در وضعیت قابل لغو نیست")

    def _on_worker_event(self, source: WorkerHandle, event: dict):
        et = event.get("type")
        with self.lock:
            if source is not self.worker:
                return
            if et == "loading":
                self.model_state = "loading"
                self.model_detail = event.get("message", "در حال بارگذاری مدل")
            elif et == "ready":
                self.model_state = "ready"
                self.loaded_mode = source.mode
                self.model_detail = event.get("message", "مدل آماده است")
                self.last_error = None
            elif et == "load_failed":
                self.model_state = "error"
                self.model_detail = "بارگذاری مدل ناموفق بود"
                self.last_error = event.get("error")
            elif et == "runtime_attestation":
                record = event.get("attestation")
                if isinstance(record, dict) and record.get("state") in ("unloaded", "unverified", "verified"):
                    # The Worker event is a read-only result; no route performs a load.
                    self.loaded_model_attestation = json.loads(json.dumps(record, ensure_ascii=False))
            elif et == "runtime_identity":
                job_id = event.get("job_id")
                job = self.jobs_cache.get(job_id)
                if job:
                    identity = event.get("identity") if isinstance(event.get("identity"), dict) else None
                    verified = identity_verification(job["execution_target"], identity)
                    job["runtime_identity"] = identity
                    job["identity_verified"] = verified
                    self.db.update_job(job_id, runtime_identity=identity, identity_verified=int(verified))
                    if not verified:
                        updates = {
                            "status": "failed",
                            "phase": "هویت Runtime با هدف درخواست‌شده مطابقت ندارد",
                            "error": "Runtime identity verification failed",
                            "completed_at": utc_now(),
                        }
                        job.update(updates)
                        self._set_execution_receipt(
                            job_id, "failed", worker=source, terminal=True, job_updates=updates
                        )
                        job["done"].set()
            elif et == "worker_heartbeat":
                job_id = event.get("job_id")
                job = self.jobs_cache.get(job_id)
                heartbeat = event.get("heartbeat_at")
                if job and event.get("worker_instance_id") == source.instance_id and isinstance(heartbeat, str):
                    receipt = self._set_execution_receipt(job_id, "running", worker=source, heartbeat_at=heartbeat)
                    if receipt is None or receipt.get("status") == "ambiguous":
                        job["status"] = "failed"
                        job["error"] = "Worker heartbeat receipt mismatch"
                        job["completed_at"] = utc_now()
                        self.db.update_job(job_id, status="failed", error=job["error"], completed_at=job["completed_at"])
                        job["done"].set()
            elif et in ("progress", "job_started", "job_completed", "job_failed", "job_cancelled"):
                job_id = event.get("job_id")
                job = self.jobs_cache.get(job_id)
                if job:
                    if et == "job_started":
                        job["status"] = "running"
                        job["phase"] = event.get("phase", "در حال اجرا")
                        job["started_at"] = event.get("started_at", utc_now())
                        self.db.update_job(job_id, status="running", phase=job["phase"], started_at=job["started_at"])
                        self._set_execution_receipt(job_id, "running", worker=source, heartbeat_at=job["started_at"])
                    elif et == "progress":
                        job["progress"] = max(0, min(99.5, float(event.get("progress", job.get("progress", 0)))))
                        job["phase"] = event.get("phase", "در حال پردازش")
                        job["step"] = event.get("step")
                        job["total_steps"] = event.get("total_steps")
                        self.db.update_job(job_id, progress=job["progress"], phase=job["phase"])
                    elif et == "job_completed":
                        updates = {
                            "status": "completed",
                            "progress": 100,
                            "phase": "تولید با موفقیت پایان یافت",
                            "output_path": event.get("output_path"),
                            "elapsed_seconds": event.get("elapsed_seconds"),
                            "completed_at": utc_now(),
                        }
                        job.update(updates)
                        self._set_execution_receipt(
                            job_id, "succeeded", worker=source, terminal=True, job_updates=updates
                        )
                        job["done"].set()
                    elif et == "job_cancelled":
                        updates = {
                            "status": "cancelled",
                            "phase": "درخواست متوقف شد؛ مدل برای آزادسازی منابع تخلیه شد",
                            "completed_at": utc_now(),
                        }
                        job.update(updates)
                        self._set_execution_receipt(
                            job_id, "cancelled", worker=source, terminal=True, job_updates=updates
                        )
                        job["done"].set()
                    elif et == "job_failed":
                        updates = {
                            "status": "failed",
                            "phase": "تولید ناموفق بود",
                            "error": event.get("error", "خطای نامشخص")[-6000:],
                            "completed_at": utc_now(),
                        }
                        job.update(updates)
                        self._set_execution_receipt(
                            job_id, "failed", worker=source, terminal=True, job_updates=updates
                        )
                        job["done"].set()
            elif et == "unloaded":
                self.model_state = "unloaded"
                self.loaded_mode = None
                self.model_detail = "مدل تخلیه شد"
            elif et == "process_exit":
                current_attestation = getattr(self, "loaded_model_attestation", {"state": "unloaded"})
                if current_attestation.get("worker", {}).get("pid") == getattr(source.process, "pid", None) and current_attestation.get("state") != "unloaded":
                    self.loaded_model_attestation = {
                        "schema_version": 1, "state": "unverified",
                        "failure_reasons": ["worker_exited_without_unload_attestation"],
                    }
                if self.model_state not in ("switching", "unloaded") and self.loaded_mode == source.mode:
                    self.model_state = "error"
                    self.model_detail = "فرایند مدل متوقف شد"
                if self.active_job_id:
                    job = self.jobs_cache.get(self.active_job_id)
                    if job and not job["done"].is_set():
                        if self.active_cancel_requested:
                            updates = {
                                "status": "cancelled",
                                "phase": "درخواست هنگام بارگذاری/اجرا لغو شد",
                                "completed_at": utc_now(),
                            }
                            job.update(updates)
                            self._set_execution_receipt(
                                job["id"], "cancelled", worker=source, terminal=True,
                                job_updates=updates,
                            )
                        else:
                            updates = {
                                "status": "failed",
                                "phase": "فرایند مدل به‌طور غیرمنتظره متوقف شد",
                                "error": "Worker exited unexpectedly",
                                "completed_at": utc_now(),
                            }
                            job.update(updates)
                            self._set_execution_receipt(
                                job["id"], "ambiguous", worker=source,
                                job_updates=updates,
                            )
                        job["done"].set()
            self.cv.notify_all()

    def _unload_worker(self):
        old = self.worker
        if old is None:
            self.loaded_mode = None
            self.model_state = "unloaded"
            return
        self.model_state = "switching"
        self.model_detail = "در حال تخلیه مدل قبلی و آزادسازی GPU1"
        old.stop(timeout=60)
        current_attestation = getattr(self, "loaded_model_attestation", {})
        if current_attestation.get("worker", {}).get("pid") == getattr(old.process, "pid", None) and current_attestation.get("state") != "unloaded":
            if old.process.poll() == 0:
                self.loaded_model_attestation = {
                    "schema_version": 1, "state": "unloaded",
                    "worker": current_attestation.get("worker"), "unloaded_at": time.time(),
                    "failure_reasons": [],
                }
            else:
                self.loaded_model_attestation = {
                    "schema_version": 1, "state": "unverified",
                    "worker": current_attestation.get("worker"),
                    "failure_reasons": ["worker_terminated_without_successful_unload"],
                }
        self.worker = None
        self.loaded_mode = None
        self.model_state = "unloaded"
        # Verify GPU1 has actually been released before loading another model.
        deadline = time.time() + 35
        while time.time() < deadline:
            rows = gpu_snapshot()
            gpu1 = next((x for x in rows if x.get("uuid") == GPU1_UUID), None)
            if gpu1 and gpu1.get("memory_used_mib", 99999) <= 1200:
                break
            time.sleep(1)
        else:
            raise RuntimeError("پس از تخلیه مدل، حافظه GPU1 به محدوده امن برنگشت؛ مدل جدید بارگذاری نشد")

    def _ensure_worker(self, mode: str):
        if self.worker and self.worker.process.poll() is None and self.worker.mode == mode and self.model_state == "ready":
            return
        if self.worker:
            self._unload_worker()
        rows = gpu_snapshot()
        gpu1 = next((row for row in rows if row.get("uuid") == GPU1_UUID), None)
        if not gpu1:
            raise RuntimeError("GPU1 با شناسه سخت‌افزاری مورد انتظار در دسترس نیست")
        memory_used_mib = gpu1.get("memory_used_mib")
        memory_total_mib = gpu1.get("memory_total_mib")
        if (
            isinstance(memory_used_mib, bool)
            or not isinstance(memory_used_mib, int)
            or isinstance(memory_total_mib, bool)
            or not isinstance(memory_total_mib, int)
            or memory_used_mib < 0
            or memory_total_mib <= 0
            or memory_used_mib > memory_total_mib
        ):
            raise RuntimeError(
                "اطلاعات حافظه GPU1 ناموجود یا نامعتبر است؛ بارگذاری مدل متوقف شد"
            )
        free_mib = memory_total_mib - memory_used_mib
        if free_mib < 22000:
            raise RuntimeError(f"حافظه آزاد GPU1 کافی نیست: {free_mib} MiB آزاد؛ حداقل 22000 MiB لازم است")
        self.model_state = "loading"
        self.model_detail = "در حال بارگذاری مدل روی GPU1؛ این مرحله ممکن است کمی طول بکشد"
        self.last_error = None
        worker = WorkerHandle(mode, self._on_worker_event)
        self.worker = worker
        if not worker.ready.wait(timeout=360):
            worker.stop(timeout=5)
            self.worker = None
            self.model_state = "error"
            raise TimeoutError("زمان بارگذاری مدل از شش دقیقه بیشتر شد")
        if worker.ready_error:
            worker.stop(timeout=5)
            self.worker = None
            self.model_state = "error"
            self.last_error = worker.ready_error
            raise RuntimeError(worker.ready_error)
        if worker.process.poll() is not None or self.model_state != "ready":
            raise RuntimeError("مدل پس از بارگذاری آماده نماند")

    def _coordinator(self):
        while not self._stop:
            try:
                task = self.task_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task["kind"] == "switch":
                with self.lock:
                    if task.get("revision") != self.switch_revision:
                        continue
                try:
                    self._ensure_worker(task["mode"])
                except Exception as exc:
                    with self.lock:
                        self.model_state = "error"
                        self.model_detail = "تعویض مدل ناموفق بود"
                        self.last_error = str(exc)
                continue
            if task["kind"] != "job":
                continue
            job_id = task["job_id"]
            with self.lock:
                job = self.jobs_cache.get(job_id)
                if not job or job["status"] == "cancelled":
                    continue
                self.active_job_id = job_id
                self.active_done = job["done"]
                self.active_cancel_requested = False
            try:
                with self.lock:
                    job["status"] = "loading"
                    job["phase"] = "در حال آماده‌سازی/بارگذاری مدل انتخاب‌شده"
                    self.db.update_job(job_id, status="loading", phase=job["phase"])
                self._ensure_worker(job["mode"])
                with self.lock:
                    if self.active_cancel_requested or job["status"] == "cancelled":
                        job["status"] = "cancelled"
                        job["phase"] = "درخواست پیش از شروع لغو شد"
                        job["completed_at"] = utc_now()
                        self.db.update_job(job_id, status="cancelled", phase=job["phase"], completed_at=job["completed_at"])
                        job["done"].set()
                        continue
                    job["status"] = "loading"
                    job["phase"] = "مدل آماده شد؛ درخواست آغاز می‌شود"
                    self.db.update_job(job_id, status="loading", phase=job["phase"])
                    worker = self.worker
                    if not worker or not worker.process or worker.process.poll() is not None:
                        raise RuntimeError("Generation Studio Worker liveness is not confirmed before dispatch")
                    dispatch_time = utc_now()
                    receipt = self._set_execution_receipt(
                        job_id, "dispatching", worker=worker, heartbeat_at=dispatch_time
                    )
                    if not receipt or receipt.get("status") != "dispatching":
                        raise RuntimeError("Generation Studio execution receipt failed validation before dispatch")
                worker.send({"type": "generate", "job_id": job_id, "request": job["request"], "execution_target": job["execution_target"]})
                deadline = time.monotonic() + 1800
                while not job["done"].is_set():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if self.worker is worker:
                            worker.stop(timeout=5)
                        self._set_execution_receipt(job_id, "ambiguous", worker=worker)
                        raise TimeoutError("زمان اجرای درخواست از ۳۰ دقیقه بیشتر شد؛ نتیجه مبهم ثبت شد")
                    job["done"].wait(timeout=min(1.0, remaining))
                    if job["done"].is_set():
                        break
                    receipt = job.get("execution_receipt") or {}
                    heartbeat = (receipt.get("worker") or {}).get("heartbeat_at")
                    try:
                        heartbeat_age = (
                            datetime.now(timezone.utc)
                            - datetime.fromisoformat(heartbeat).astimezone(timezone.utc)
                        ).total_seconds()
                    except (TypeError, ValueError):
                        heartbeat_age = float("inf")
                    if worker.process.poll() is not None or heartbeat_age > 10 or heartbeat_age < -5:
                        if worker.process.poll() is None:
                            worker.stop(timeout=5)
                        self._set_execution_receipt(job_id, "ambiguous", worker=worker)
                        raise RuntimeError("Generation Studio Worker liveness lost; result is ambiguous")
                if job["status"] == "cancelled":
                    # Cancellation exits the worker to guarantee clean GPU release.
                    if self.worker:
                        self._unload_worker()
            except Exception as exc:
                with self.lock:
                    if not job["done"].is_set():
                        if self.active_cancel_requested:
                            updates = {
                                "status": "cancelled",
                                "phase": "درخواست هنگام بارگذاری/اجرا لغو شد",
                                "completed_at": utc_now(),
                            }
                            job.update(updates)
                            receipt = job.get("execution_receipt") or {}
                            has_dispatch = bool(receipt.get("dispatched_at"))
                            worker = self.worker if has_dispatch else None
                            self._set_execution_receipt(
                                job_id, "cancelled", worker=worker, terminal=True,
                                job_updates=updates,
                            )
                        else:
                            updates = {
                                "status": "failed",
                                "phase": "خطا در اجرای درخواست",
                                "error": str(exc),
                                "completed_at": utc_now(),
                            }
                            job.update(updates)
                            receipt = job.get("execution_receipt") or {}
                            has_dispatch = bool(receipt.get("dispatched_at"))
                            worker = self.worker if has_dispatch else None
                            self._set_execution_receipt(
                                job_id,
                                "ambiguous" if has_dispatch else "failed",
                                worker=worker,
                                terminal=not has_dispatch,
                                job_updates=updates,
                            )
                            self.last_error = str(exc)
                            self.model_detail = str(exc)[:500]
                        job["done"].set()
            finally:
                self._cleanup_job_uploads(job)
                with self.lock:
                    self.active_job_id = None
                    self.active_done = None
                    self.active_cancel_requested = False
                    self.cv.notify_all()

    def status(self):
        with self.lock:
            active = self.jobs_cache.get(self.active_job_id) if self.active_job_id else None
            queued = [j for j in self.jobs_cache.values() if j["status"] == "queued"]
            selected_mode = self.selected_mode
            loaded_mode = self.loaded_mode
            model_state = self.model_state
            model_detail = self.model_detail
            last_error = self.last_error
            queue_size = self.task_queue.qsize()
        return {
            "api_version": API_VERSION,
            "server_version": SERVER_VERSION,
            "selected_mode": selected_mode,
            "loaded_mode": loaded_mode,
            "model_state": model_state,
            "model_detail": self._public_error(model_detail),
            "last_error": self._public_error(last_error),
            "active_job": self._public_job(active) if active else None,
            "queued_count": len(queued),
            "queue_depth": queue_size,
            "gpus": gpu_snapshot(),
            "ram": ram_snapshot(),
        }

    @staticmethod
    def _public_error(value):
        if not value:
            return value
        text = str(value).splitlines()[0][:600]
        text = re.sub(r"""(?:"/[^"\n]*"|'/[^'\n]*'|/(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9._-]+)""", "[path]", text)
        return text

    @classmethod
    def _public_job(cls, job):
        if not job:
            return None
        fields = ("id", "mode", "status", "progress", "phase", "prompt", "created_at", "completed_at", "error", "elapsed_seconds", "step", "total_steps", "execution_target", "runtime_identity", "identity_verified")
        public = {k: job.get(k) for k in fields}
        public["error"] = cls._public_error(public.get("error"))
        if job.get("output_path"):
            public["download_url"] = f"/api/jobs/{job['id']}/file"
        return public

    def jobs(self):
        return [self._public_job(j) for j in self.db.list_jobs(40)]

    def get_runtime_attestation(self):
        with self.lock:
            return json.loads(json.dumps(self.loaded_model_attestation, ensure_ascii=False))

    def shutdown(self):
        self._stop = True
        try:
            if self.worker:
                self._unload_worker()
        except Exception:
            pass


MANAGER = StudioManager()
CONFIG = load_config()


class Handler(BaseHTTPRequestHandler):
    server_version = "AI-Generation-Studio/1.5"
    _TAILSCALE_NETWORK = ipaddress.ip_network("100.64.0.0/10")

    def log_message(self, fmt, *args):
        try:
            with open(LOGS / "http.log", "a", encoding="utf-8") as f:
                f.write(f"{utc_now()} {self.address_string()} {fmt % args}\n")
        except Exception:
            pass

    def _trusted_network_client(self):
        try:
            address = ipaddress.ip_address(self.client_address[0])
            if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
                address = address.ipv4_mapped
            return (
                address.is_loopback
                or address.is_private
                or address.is_link_local
                or address in self._TAILSCALE_NETWORK
            )
        except (TypeError, ValueError):
            return False

    def _auth(self):
        # Studio's local/private/Tailscale network is the trusted boundary used by
        # local clients such as MediaCore. Public network clients still need Basic.
        if self._trusted_network_client():
            return True
        header = self.headers.get("Authorization", "")
        try:
            scheme, token = header.split(" ", 1)
            if scheme.lower() != "basic":
                raise ValueError
            username, password = base64.b64decode(token).decode("utf-8").split(":", 1)
            ok = hmac.compare_digest(username, CONFIG["auth"]["username"]) and check_password(password, CONFIG["auth"]["password_hash"])
        except Exception:
            ok = False
        if ok:
            return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="AI Generation Studio", charset="UTF-8"')
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def _json(self, data, status=200):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            raise ValueError("اندازه درخواست نامعتبر است")
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            return self._json({"ok": True, "api_version": API_VERSION, "server_version": SERVER_VERSION})
        if not self._auth():
            return
        if path == "/":
            raw = (APP_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/version":
            return self._json({"api_version": API_VERSION, "server_version": SERVER_VERSION})
        if path == "/api/attestation":
            return self._json(MANAGER.get_runtime_attestation())
        if path == "/api/runtime":
            return self._json({"api_version": API_VERSION, "authoritative": {"pinned_targets": {mode: {k: v for k, v in spec.items() if k != "operations"} | {"operations": sorted(spec["operations"])} for mode, spec in PINNED_TARGETS.items()}, "gpu_assignment": "GPU1"}, "unknown": ["per-job loaded runtime identity until Worker emits runtime_identity"], "empirical": {"active_runtime_identity": MANAGER.jobs_cache.get(MANAGER.active_job_id, {}).get("runtime_identity") if MANAGER.active_job_id else None}})
        if path == "/api/status":
            return self._json(MANAGER.status())
        if path == "/api/jobs":
            return self._json({"jobs": MANAGER.jobs()})
        receipt_match = re.fullmatch(r"/api/jobs/([a-f0-9]+)/receipt", path)
        if receipt_match:
            try:
                return self._json(MANAGER.get_execution_receipt(receipt_match.group(1)))
            except KeyError:
                return self._json({"error": "درخواست پیدا نشد"}, 404)
        m = re.fullmatch(r"/api/jobs/([a-f0-9]+)/file", path)
        if m:
            job = MANAGER.db.get_job(m.group(1))
            if not job or not job.get("output_path"):
                return self._json({"error": "خروجی پیدا نشد"}, 404)
            file_path = Path(job["output_path"]).resolve()
            if file_path.parent not in (OUTPUTS["image"].resolve(), OUTPUTS["video"].resolve()) or not file_path.is_file():
                return self._json({"error": "فایل خروجی در دسترس نیست"}, 404)
            mime = "image/png" if file_path.suffix.lower() == ".png" else "video/mp4"
            raw = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Content-Disposition", f'inline; filename="{file_path.name}"')
            self.send_header("Cache-Control", "private, max-age=3600")
            self.end_headers()
            self.wfile.write(raw)
            return
        return self._json({"error": "مسیر پیدا نشد"}, 404)

    def do_POST(self):
        if not self._auth():
            return
        path = urlparse(self.path).path
        try:
            payload = self._body()
            if path == "/api/mode":
                MANAGER.set_mode(payload.get("mode"))
                return self._json({"ok": True, "status": MANAGER.status()}, 202)
            if path == "/api/jobs":
                result = MANAGER.submit(payload, self.headers.get("Idempotency-Key"))
                return self._json({"ok": True, **result}, 200 if result["idempotent_replay"] else 202)
            m = re.fullmatch(r"/api/jobs/([a-f0-9]+)/cancel", path)
            if m:
                result = MANAGER.cancel(m.group(1))
                return self._json({"ok": True, "result": result}, 202)
            return self._json({"error": "مسیر پیدا نشد"}, 404)
        except MaintenanceModeError as exc:
            return self._json({"error": str(exc)}, 503)
        except KeyError as exc:
            return self._json({"error": str(exc)}, 404)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 409 if isinstance(exc, IdempotencyConflict) else 400)
        except Exception as exc:
            return self._json({"error": str(exc)}, 500)


# TLS_ACCEPT_THREAD_FIX_V2
class TLSHTTPServer(ThreadingHTTPServer):
    """Bounded HTTPS server; TLS handshake runs outside the accept loop."""
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True
    request_queue_size = 64
    max_request_threads = 32
    tls_handshake_timeout = 8
    client_socket_timeout = 120

    def __init__(self, server_address, RequestHandlerClass, *args, **kwargs):
        self._request_slots = threading.BoundedSemaphore(self.max_request_threads)
        self.ssl_context = None
        super().__init__(server_address, RequestHandlerClass, *args, **kwargs)

    def get_request(self):
        # Accept the TCP connection quickly. TLS handshake is explicitly deferred.
        sock, client_address = super().get_request()
        try:
            if self.ssl_context is None:
                raise RuntimeError("TLS SSLContext was not configured")
            tls_sock = self.ssl_context.wrap_socket(
                sock,
                server_side=True,
                do_handshake_on_connect=False,
            )
            return tls_sock, client_address
        except Exception:
            sock.close()
            raise

    def process_request(self, request, client_address):
        # Do not wait for a free worker in the accept loop.
        if not self._request_slots.acquire(blocking=False):
            request.close()
            return
        thread = threading.Thread(
            target=self.process_request_thread,
            args=(request, client_address),
            name="studio-https-client",
            daemon=self.daemon_threads,
        )
        try:
            thread.start()
        except Exception:
            self._request_slots.release()
            request.close()
            raise

    def process_request_thread(self, request, client_address):
        try:
            request.settimeout(self.tls_handshake_timeout)
            request.do_handshake()
            request.settimeout(self.client_socket_timeout)
        except (ssl.SSLError, OSError, TimeoutError):
            try:
                request.close()
            except OSError:
                pass
            finally:
                self._request_slots.release()
            return

        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()


def main():
    cert = Path(CONFIG.get("tls_cert", str(ROOT / "certs/server.crt")))
    key = Path(CONFIG.get("tls_key", str(ROOT / "certs/server.key")))
    host = CONFIG.get("host", "0.0.0.0")
    port = int(CONFIG.get("port", 8780))
    httpd = TLSHTTPServer((host, port), Handler)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    if not cert.is_file() or not key.is_file():
        raise RuntimeError(f"TLS certificate or private key not found: {cert}")
    ctx.load_cert_chain(str(cert), str(key))

    def reload_tls_certificate(_signum, _frame):
        # SIGHUP hot-reloads the public Tailscale certificate without restarting
        # the service or unloading a model that is resident on GPU1.
        try:
            ctx.load_cert_chain(str(cert), str(key))
            print("AI Generation Studio TLS certificate reloaded in place", flush=True)
        except Exception as exc:
            print(f"TLS certificate hot-reload failed; previous context remains active: {exc}", flush=True)

    signal.signal(signal.SIGHUP, reload_tls_certificate)
    httpd.ssl_context = ctx
    print(f"AI Generation Studio listening on https://{host}:{port}", flush=True)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        MANAGER.shutdown()


if __name__ == "__main__":
    main()
