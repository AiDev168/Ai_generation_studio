#!/usr/bin/env python3
"""AI Generation Studio - isolated, standard-library control plane."""
from __future__ import annotations

import base64
import csv
import hashlib
import hmac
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

for p in (UPLOADS, LOGS, DB_PATH.parent, *OUTPUTS.values()):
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
    cmd = [
        "/usr/bin/nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,uuid,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3, check=True)
        rows = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            if len(row) < 9:
                continue
            rows.append({
                "index": int(row[0]), "name": row[1], "pci_bus": row[2], "uuid": row[3],
                "memory_used_mib": int(float(row[4])), "memory_total_mib": int(float(row[5])),
                "utilization_pct": int(float(row[6])), "temperature_c": int(float(row[7])),
                "power_w": round(float(row[8]), 1) if row[8].strip() not in ("[Not Supported]", "N/A") else None,
            })
        return rows
    except Exception as exc:
        return [{"error": str(exc)}]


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


class Database:
    def __init__(self):
        self.lock = threading.Lock()
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL,
                progress REAL NOT NULL DEFAULT 0, phase TEXT NOT NULL DEFAULT '',
                prompt TEXT NOT NULL DEFAULT '', params TEXT NOT NULL DEFAULT '{}',
                output_path TEXT, error TEXT, created_at TEXT NOT NULL,
                started_at TEXT, completed_at TEXT, elapsed_seconds REAL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC)")
            db.execute("UPDATE jobs SET status='interrupted', phase='سرور پیش از پایان درخواست متوقف شد', completed_at=? WHERE status IN ('queued','loading','running','switching')", (utc_now(),))

    def connect(self):
        db = sqlite3.connect(DB_PATH, timeout=10, check_same_thread=False)
        db.row_factory = sqlite3.Row
        return db

    def insert_job(self, job: dict):
        with self.lock, self.connect() as db:
            db.execute("INSERT INTO jobs(id,mode,status,progress,phase,prompt,params,created_at) VALUES(?,?,?,?,?,?,?,?)",
                       (job["id"], job["mode"], job["status"], job["progress"], job["phase"], job["prompt"], json.dumps(job["params"], ensure_ascii=False), job["created_at"]))

    def update_job(self, job_id: str, **fields):
        if not fields:
            return
        allowed = {"status", "progress", "phase", "output_path", "error", "started_at", "completed_at", "elapsed_seconds", "params"}
        values = {k: (json.dumps(v, ensure_ascii=False) if k == "params" else v) for k, v in fields.items() if k in allowed}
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
        try:
            d["params"] = json.loads(d.get("params") or "{}")
        except Exception:
            d["params"] = {}
        return d


class WorkerHandle:
    def __init__(self, mode: str, on_event):
        self.mode = mode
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
        self.last_error = None
        self.switch_revision = 0
        self._stop = False
        self._thread = threading.Thread(target=self._coordinator, daemon=True)
        self._thread.start()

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

    def submit(self, payload: dict):
        if MAINTENANCE_LOCK.exists():
            raise MaintenanceModeError("پنل موقتاً در حال نگهداری است؛ درخواست جدید پذیرفته نمی‌شود.")
        mode = payload.get("mode")
        if mode not in ("image", "video"):
            raise ValueError("حالت تولید نامعتبر است")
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
            }
            with self.lock:
                if MAINTENANCE_LOCK.exists():
                    raise MaintenanceModeError("پنل وارد حالت نگهداری شد؛ فایل‌های موقت پاک و درخواست ثبت نشد.")
                if mode != self.selected_mode:
                    raise ValueError("حالت تولید هنگام بارگذاری فایل تغییر کرد؛ دوباره درخواست را ثبت کنید")
                self.db.insert_job(job)
                self.jobs_cache[job_id] = {**job, "request": prepared, "done": threading.Event()}
                self.task_queue.put({"kind": "job", "job_id": job_id})
            return job_id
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
            elif et in ("progress", "job_started", "job_completed", "job_failed", "job_cancelled"):
                job_id = event.get("job_id")
                job = self.jobs_cache.get(job_id)
                if job:
                    if et == "job_started":
                        job["status"] = "running"
                        job["phase"] = event.get("phase", "در حال اجرا")
                        job["started_at"] = event.get("started_at", utc_now())
                        self.db.update_job(job_id, status="running", phase=job["phase"], started_at=job["started_at"])
                    elif et == "progress":
                        job["progress"] = max(0, min(99.5, float(event.get("progress", job.get("progress", 0)))))
                        job["phase"] = event.get("phase", "در حال پردازش")
                        job["step"] = event.get("step")
                        job["total_steps"] = event.get("total_steps")
                        self.db.update_job(job_id, progress=job["progress"], phase=job["phase"])
                    elif et == "job_completed":
                        job["status"] = "completed"
                        job["progress"] = 100
                        job["phase"] = "تولید با موفقیت پایان یافت"
                        job["output_path"] = event.get("output_path")
                        job["elapsed_seconds"] = event.get("elapsed_seconds")
                        job["completed_at"] = utc_now()
                        self.db.update_job(job_id, status="completed", progress=100, phase=job["phase"], output_path=job["output_path"], elapsed_seconds=job["elapsed_seconds"], completed_at=job["completed_at"])
                        job["done"].set()
                    elif et == "job_cancelled":
                        job["status"] = "cancelled"
                        job["phase"] = "درخواست متوقف شد؛ مدل برای آزادسازی منابع تخلیه شد"
                        job["completed_at"] = utc_now()
                        self.db.update_job(job_id, status="cancelled", phase=job["phase"], completed_at=job["completed_at"])
                        job["done"].set()
                    elif et == "job_failed":
                        job["status"] = "failed"
                        job["phase"] = "تولید ناموفق بود"
                        job["error"] = event.get("error", "خطای نامشخص")[-6000:]
                        job["completed_at"] = utc_now()
                        self.db.update_job(job_id, status="failed", phase=job["phase"], error=job["error"], completed_at=job["completed_at"])
                        job["done"].set()
            elif et == "unloaded":
                self.model_state = "unloaded"
                self.loaded_mode = None
                self.model_detail = "مدل تخلیه شد"
            elif et == "process_exit":
                if self.model_state not in ("switching", "unloaded") and self.loaded_mode == source.mode:
                    self.model_state = "error"
                    self.model_detail = "فرایند مدل متوقف شد"
                if self.active_job_id:
                    job = self.jobs_cache.get(self.active_job_id)
                    if job and not job["done"].is_set():
                        if self.active_cancel_requested:
                            job["status"] = "cancelled"
                            job["phase"] = "درخواست هنگام بارگذاری/اجرا لغو شد"
                            self.db.update_job(job["id"], status="cancelled", phase=job["phase"], completed_at=utc_now())
                        else:
                            job["status"] = "failed"
                            job["phase"] = "فرایند مدل به‌طور غیرمنتظره متوقف شد"
                            job["error"] = "Worker exited unexpectedly"
                            self.db.update_job(job["id"], status="failed", phase=job["phase"], error=job["error"], completed_at=utc_now())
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
        free_mib = gpu1["memory_total_mib"] - gpu1["memory_used_mib"]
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
                worker.send({"type": "generate", "job_id": job_id, "request": job["request"]})
                if not job["done"].wait(timeout=1800):
                    raise TimeoutError("زمان اجرای درخواست از ۳۰ دقیقه بیشتر شد")
                if job["status"] == "cancelled":
                    # Cancellation exits the worker to guarantee clean GPU release.
                    if self.worker:
                        self._unload_worker()
            except Exception as exc:
                with self.lock:
                    if not job["done"].is_set():
                        if self.active_cancel_requested:
                            job["status"] = "cancelled"
                            job["phase"] = "درخواست هنگام بارگذاری/اجرا لغو شد"
                            self.db.update_job(job_id, status="cancelled", phase=job["phase"], completed_at=utc_now())
                        else:
                            job["status"] = "failed"
                            job["phase"] = "خطا در اجرای درخواست"
                            job["error"] = str(exc)
                            self.db.update_job(job_id, status="failed", phase=job["phase"], error=job["error"], completed_at=utc_now())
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
            "selected_mode": selected_mode,
            "loaded_mode": loaded_mode,
            "model_state": model_state,
            "model_detail": model_detail,
            "last_error": last_error,
            "active_job": self._public_job(active) if active else None,
            "queued_count": len(queued),
            "queue_depth": queue_size,
            "gpus": gpu_snapshot(),
            "ram": ram_snapshot(),
        }

    @staticmethod
    def _public_job(job):
        if not job:
            return None
        return {k: job.get(k) for k in ("id", "mode", "status", "progress", "phase", "prompt", "created_at", "output_path", "error", "elapsed_seconds", "step", "total_steps")}

    def jobs(self):
        result = []
        cache_ids = set()
        for j in self.db.list_jobs(40):
            cache_ids.add(j["id"])
            result.append(j)
        return result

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
    server_version = "AIStudio/1.0"

    def log_message(self, fmt, *args):
        try:
            with open(LOGS / "http.log", "a", encoding="utf-8") as f:
                f.write(f"{utc_now()} {self.address_string()} {fmt % args}\n")
        except Exception:
            pass

    def _auth(self):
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
            return self._json({"ok": True})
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
        if path == "/api/status":
            return self._json(MANAGER.status())
        if path == "/api/jobs":
            rows = MANAGER.jobs()
            for row in rows:
                row["download_url"] = f"/api/jobs/{row['id']}/file" if row.get("output_path") else None
            return self._json({"jobs": rows})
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
                job_id = MANAGER.submit(payload)
                return self._json({"ok": True, "job_id": job_id}, 202)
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
            return self._json({"error": str(exc)}, 400)
        except Exception as exc:
            return self._json({"error": str(exc)}, 500)


class TLSHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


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
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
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
