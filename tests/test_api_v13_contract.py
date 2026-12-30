import ast
import asyncio
import base64
import hashlib
import importlib.util
import io
import json
import multiprocessing
import runpy
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SERVER_PATH = Path(__file__).parents[1] / "app" / "server.py"
WORKER_PATH = Path(__file__).parents[1] / "app" / "worker.py"
ATTESTATION_PATH = Path(__file__).parents[1] / "app" / "attestation.py"
MEDIACORE_HTTP_PATH = Path("/srv/ai/projects/Ai_MediaStudio_Core/backend/src/mediacore/adapters/http.py")

def load_worker_without_runtime_side_effects():
    tree = ast.parse(WORKER_PATH.read_text())
    kept = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "mkdir":
            continue
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Subscript) and isinstance(t.value, ast.Attribute) and isinstance(t.value.value, ast.Name) and t.value.value.id == "os" and t.value.attr == "environ" for t in node.targets):
                continue
            if any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "sys" and t.attr == "stdout" for t in node.targets):
                continue
        kept.append(node)
    code = compile(ast.fix_missing_locations(ast.Module(body=kept, type_ignores=[])), str(WORKER_PATH), "exec")
    namespace = {"__file__": str(WORKER_PATH), "__name__": "studio_worker_contract_test"}
    exec(code, namespace)
    namespace["PROTOCOL"] = io.StringIO()
    return namespace

def load_server_without_singleton():
    tree = ast.parse(SERVER_PATH.read_text())
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {"MANAGER", "CONFIG"} for t in node.targets))]
    module = ast.Module(body=tree.body, type_ignores=[])
    code = compile(ast.fix_missing_locations(module), str(SERVER_PATH), "exec")
    namespace = {"__file__": str(SERVER_PATH), "__name__": "studio_server_contract_test"}
    exec(code, namespace)
    return namespace

class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = load_server_without_singleton()
        cls.worker_api = load_worker_without_runtime_side_effects()
        cls.attestation = runpy.run_path(str(ATTESTATION_PATH))
        spec = importlib.util.spec_from_file_location("attestation", ATTESTATION_PATH)
        cls.attestation_module = importlib.util.module_from_spec(spec)
        sys.modules["attestation"] = cls.attestation_module
        spec.loader.exec_module(cls.attestation_module)
        cls.real_worker_emit = cls.worker_api["emit"]

    def setUp(self):
        self.worker_api["emit"] = ContractTests.__dict__["real_worker_emit"]
        self.temp = tempfile.TemporaryDirectory()
        self.api["DB_PATH"] = Path(self.temp.name) / "studio.sqlite3"
        self.original_uploads = self.api["UPLOADS"]
        self.original_outputs = self.api["OUTPUTS"]
        self.api["UPLOADS"] = Path(self.temp.name) / "uploads"
        self.api["UPLOADS"].mkdir()
        self.api["OUTPUTS"] = {"image": Path(self.temp.name) / "out-image", "video": Path(self.temp.name) / "out-video"}
        self.db = self.api["Database"]()

    def tearDown(self):
        self.api["UPLOADS"] = self.original_uploads
        self.api["OUTPUTS"] = self.original_outputs
        self.temp.cleanup()

    def target(self, mode="image", operation="text_to_image", backend="hidream"):
        p = self.api["PINNED_TARGETS"][mode]
        return {"engine": p["engine"], "model_id": p["model_id"], "revision": p["revision"], "operation_id": operation, "backend": backend}

    def job(self, target):
        return {"id": "abc123", "mode": "image", "status": "queued", "progress": 0, "phase": "queued", "prompt": "test", "params": {}, "created_at": "2026-01-01T00:00:00+00:00", "execution_target": target}

    def test_api_version_15_and_health_metadata(self):
        self.assertEqual(self.api["API_VERSION"], "1.5")
        self.assertEqual(self.api["SERVER_VERSION"], "1.5")
        handler_cls = self.api["Handler"]
        self.assertEqual(handler_cls.server_version, "AI-Generation-Studio/1.5")
        handler = handler_cls.__new__(handler_cls)
        handler.path = "/api/version"; handler._auth = lambda: True
        captured = {}; handler._json = lambda data, status=200: captured.update(data=data, status=status)
        handler.do_GET()
        self.assertEqual(captured["data"], {"api_version": "1.5", "server_version": "1.5"})
        handler.path = "/health"; captured.clear()
        handler.do_GET()
        self.assertEqual(captured["data"], {"ok": True, "api_version": "1.5", "server_version": "1.5"})

    def test_http_auth_contract_trusts_local_panel_clients_and_preserves_remote_protection(self):
        api = self.api
        class QuietHandler(api["Handler"]):
            def log_message(self, fmt, *args):
                pass

        password = "contract-test-password"
        salt = b"studio-auth-test"
        encoded = "pbkdf2_sha256$1000$%s$%s" % (
            salt.hex(),
            hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000).hex(),
        )
        old_manager, old_config = api.get("MANAGER"), api.get("CONFIG")
        class RouteManager:
            def status(self): return {"api_version": "1.5", "model_state": "unloaded"}
            def jobs(self): return []
            def get_runtime_attestation(self): return {"schema_version": 1, "state": "unloaded"}
        api["MANAGER"] = RouteManager()
        api["CONFIG"] = {"auth": {"username": "panel", "password_hash": encoded}}
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(base + "/health", timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["ok"], True)

            for path in ("/", "/api/version", "/api/status", "/api/jobs", "/api/attestation"):
                with urlopen(base + path, timeout=3) as response:
                    self.assertEqual(response.status, 200, path)
                    if path == "/":
                        self.assertIn(b"Panel build 1.3", response.read())

            request = Request(base + "/api/no-such-route", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with self.assertRaises(HTTPError) as caught:
                urlopen(request, timeout=3)
            self.assertEqual(caught.exception.code, 404)

            auth = "Basic " + base64.b64encode(b"panel:contract-test-password").decode()
            request = Request(base + "/api/version", headers={"Authorization": auth})
            with urlopen(request, timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read()), {"api_version": "1.5", "server_version": "1.5"})
            request = Request(base + "/", headers={"Authorization": auth})
            with urlopen(request, timeout=3) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(b"Panel build 1.3", response.read())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            if old_manager is None:
                api.pop("MANAGER", None)
            else:
                api["MANAGER"] = old_manager
            if old_config is None:
                api.pop("CONFIG", None)
            else:
                api["CONFIG"] = old_config

    def test_mediacore_http_transport_integrates_with_real_studio_handler(self):
        if not MEDIACORE_HTTP_PATH.is_file():
            self.skipTest("MediaCore JsonHttpClient source is not available in this workspace")
        spec = importlib.util.spec_from_file_location("studio_test_mediacore_http", MEDIACORE_HTTP_PATH)
        http_module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = http_module
        spec.loader.exec_module(http_module)

        api = self.api
        old_manager, old_config = api.get("MANAGER"), api.get("CONFIG")
        manager = api["StudioManager"]()
        password = "mediacore-integration-password"
        salt = b"mediacore-integration-salt"
        encoded = "pbkdf2_sha256$1000$%s$%s" % (
            salt.hex(),
            hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000).hex(),
        )
        api["MANAGER"] = manager
        api["CONFIG"] = {"auth": {"username": "mediacore", "password_hash": encoded}}
        class QuietHandler(api["Handler"]):
            def log_message(self, fmt, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{server.server_address[1]}/"
        try:
            unauthenticated = http_module.JsonHttpClient(base_url=base_url)
            self.assertEqual(
                asyncio.run(unauthenticated.get("api/version")),
                {"api_version": "1.5", "server_version": "1.5"},
            )

            client = http_module.JsonHttpClient(
                base_url=base_url,
                basic_auth=("mediacore", password),
            )
            self.assertEqual(
                asyncio.run(client.get("api/version")),
                {"api_version": "1.5", "server_version": "1.5"},
            )
            status = asyncio.run(client.get("api/status"))
            self.assertEqual(status["api_version"], "1.5")
            self.assertIsNone(status["active_job"])
            self.assertEqual(asyncio.run(client.get("api/jobs")), {"jobs": []})
            self.assertEqual(asyncio.run(client.get("api/attestation"))["state"], "unloaded")

            with self.assertRaises(http_module.AdapterHTTPError) as caught:
                asyncio.run(unauthenticated.post("api/jobs", {"mode": "image", "prompt": "must-not-queue"}))
            self.assertEqual(caught.exception.status_code, 400)
            self.assertEqual(manager.task_queue.qsize(), 0)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            manager.shutdown()
            if old_manager is None:
                api.pop("MANAGER", None)
            else:
                api["MANAGER"] = old_manager
            if old_config is None:
                api.pop("CONFIG", None)
            else:
                api["CONFIG"] = old_config

    def test_public_network_peer_still_requires_basic_auth_on_all_routes(self):
        api = self.api
        password = "public-peer-test-password"
        salt = b"public-peer-test-salt"
        encoded = "pbkdf2_sha256$1000$%s$%s" % (
            salt.hex(),
            hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000).hex(),
        )
        old_config = api.get("CONFIG")
        api["CONFIG"] = {"auth": {"username": "panel", "password_hash": encoded}}

        class PublicPeerServer(ThreadingHTTPServer):
            peer_ip = "8.8.8.8"
            def get_request(self):
                request, peer = super().get_request()
                return request, (self.peer_ip, peer[1])

        class QuietHandler(api["Handler"]):
            def log_message(self, fmt, *args):
                pass
            def address_string(self):
                return self.client_address[0]

        server = PublicPeerServer(("127.0.0.1", 0), QuietHandler)
        server.daemon_threads = True
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            with urlopen(base + "/health", timeout=3) as response:
                self.assertEqual(response.status, 200)
            for path in ("/", "/api/version", "/api/status", "/api/jobs", "/api/attestation"):
                with self.assertRaises(HTTPError) as caught:
                    urlopen(base + path, timeout=3)
                self.assertEqual(caught.exception.code, 401, path)
                self.assertIn("Basic", caught.exception.headers.get("WWW-Authenticate", ""), path)
            request = Request(
                base + "/api/jobs",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as caught:
                urlopen(request, timeout=3)
            self.assertEqual(caught.exception.code, 401)
            server.peer_ip = "100.100.12.34"
            with urlopen(base + "/api/version", timeout=3) as response:
                self.assertEqual(response.status, 200)
            server.peer_ip = "8.8.8.8"
            request = Request(
                base + "/api/version",
                headers={"Authorization": "Basic " + base64.b64encode(b"panel:public-peer-test-password").decode()},
            )
            with urlopen(request, timeout=3) as response:
                self.assertEqual(response.status, 200)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
            if old_config is None:
                api.pop("CONFIG", None)
            else:
                api["CONFIG"] = old_config

    def test_api_version_15_is_separate_from_static_panel_build(self):
        ui = (SERVER_PATH.parent / "index.html").read_text()
        self.assertIn("Panel build 1.3", ui)
        self.assertIn("api('/api/version')", ui)
        self.assertIn("API ${d.api_version} · server ${d.server_version}", ui)
        self.assertNotIn("Panel build 1.4", ui)

    def test_authenticated_attestation_endpoint_only_projects_current_record(self):
        record = {"schema_version": 1, "state": "unverified", "failure_reasons": ["test"]}
        class FakeManager:
            def get_runtime_attestation(self): return record
        self.api["MANAGER"] = FakeManager()
        handler = self.api["Handler"].__new__(self.api["Handler"])
        handler.path = "/api/attestation"; handler._auth = lambda: True
        captured = {}; handler._json = lambda data, status=200: captured.update(data=data, status=status)
        handler.do_GET()
        self.assertEqual(captured["data"], record)
        self.assertEqual(captured["status"], 200)

    def test_authenticated_job_receipt_endpoint_returns_only_durable_receipt(self):
        target = self.target()
        manager = self._submission_manager()
        submitted = manager.submit(
            {"execution_target": target, "prompt": "receipt", "params": {}},
            "receipt-endpoint-key",
        )
        self.api["MANAGER"] = manager
        handler = self.api["Handler"].__new__(self.api["Handler"])
        handler.path = f"/api/jobs/{submitted['job_id']}/receipt"
        handler._auth = lambda: True
        captured = {}
        handler._json = lambda data, status=200: captured.update(data=data, status=status)
        handler.do_GET()
        self.assertEqual(captured["status"], 200)
        self.assertEqual(captured["data"]["provider_job_id"], submitted["job_id"])
        self.assertEqual(captured["data"]["execution_target"], target)
        self.assertEqual(captured["data"]["operation_id"], target["operation_id"])
        self.assertNotIn("request_json", captured["data"])

    def test_worker_death_marks_dispatched_receipt_ambiguous_and_recovery_does_not_requeue(self):
        target = self.target()
        manager = self._submission_manager()
        submitted = manager.submit(
            {"execution_target": target, "prompt": "worker death", "params": {}},
            "worker-death-key",
        )
        job_id = submitted["job_id"]
        class FakeProcess:
            pid = 808
            def poll(self): return 1
        class FakeWorker:
            mode = "image"
            instance_id = "8" * 32
            started_at = "2026-12-29T08:00:00+00:00"
            process = FakeProcess()
        worker = FakeWorker()
        manager.worker = worker
        manager.cv = threading.Condition(manager.lock)
        manager.active_job_id = job_id
        manager.active_cancel_requested = False
        manager.model_state = "ready"
        manager.loaded_mode = "image"
        manager.loaded_model_attestation = {"state": "unloaded"}
        manager._set_execution_receipt(job_id, "dispatching", worker=worker)
        manager._on_worker_event(worker, {"type": "process_exit", "returncode": 1})
        receipt = self.db.get_job(job_id)["execution_receipt"]
        self.assertEqual(receipt["status"], "ambiguous")
        self.assertFalse(receipt["worker"]["alive"])
        self.assertTrue(manager.jobs_cache[job_id]["done"].is_set())

        recovering = self.api["StudioManager"].__new__(self.api["StudioManager"])
        recovering.db = self.db
        recovering.jobs_cache = {}
        recovering.task_queue = __import__("queue").Queue()
        self.db.update_job(job_id, status="interrupted")
        recovering._mark_recovered_dispatches_ambiguous()
        recovering._recover_persisted_jobs()
        self.assertEqual(recovering.task_queue.qsize(), 0)
        self.assertEqual(self.db.get_job(job_id)["execution_receipt"]["status"], "ambiguous")

    def test_worker_timeout_stops_worker_before_admission_is_released(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.selected_mode = "image"; manager.model_state = "unloaded"; manager.loaded_mode = None
        manager.switch_revision = 0; manager.db = self.db; manager.jobs_cache = {}
        manager.task_queue = __import__("queue").Queue(); manager._stop = False
        manager.active_job_id = None; manager.active_done = None; manager.active_cancel_requested = False
        target = self.target()
        submitted = manager.submit({"execution_target": target, "prompt": "timeout", "params": {}}, "timeout-key")
        job_id = submitted["job_id"]
        class FakeDone:
            def __init__(self): self.done = False
            def is_set(self): return self.done
            def set(self): self.done = True
            def wait(self, timeout=None): return self.done
        manager.jobs_cache[job_id]["done"] = FakeDone()
        manager._ensure_worker = lambda _mode: None
        ticks = iter((0.0, 1801.0))
        original_monotonic = self.api["time"].monotonic
        self.api["time"].monotonic = lambda: next(ticks)
        class Process:
            pid = 123
            returncode = None
            def poll(self): return self.returncode
        class FakeWorker:
            instance_id = "9" * 32
            started_at = "2026-12-29T08:00:00+00:00"
            mode = "image"
            def __init__(self): self.process = Process(); self.sent = 0; self.stopped = False
            def send(self, _payload): self.sent += 1
            def stop(self, timeout=5):
                self.stopped = True
                self.process.returncode = 1
                manager._on_worker_event(self, {"type": "process_exit", "returncode": 1})
                manager._stop = True
        worker = FakeWorker()
        manager.worker = worker
        try:
            manager._coordinator()
        finally:
            self.api["time"].monotonic = original_monotonic
        receipt = self.db.get_job(job_id)["execution_receipt"]
        self.assertTrue(worker.stopped)
        self.assertEqual(worker.sent, 1)
        self.assertEqual(receipt["status"], "ambiguous")
        self.assertFalse(receipt["worker"]["alive"])

    def test_confirmed_worker_cancellation_persists_terminal_receipt(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.selected_mode = "image"; manager.model_state = "ready"; manager.loaded_mode = "image"
        manager.db = self.db; manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        target = self.target()
        submitted = manager.submit({"execution_target": target, "prompt": "cancel", "params": {}}, "cancel-receipt-key")
        job_id = submitted["job_id"]
        class Process:
            pid = 432
            def poll(self): return None
        class FakeWorker:
            mode = "image"
            instance_id = "4" * 32
            started_at = "2026-12-29T08:00:00+00:00"
            process = Process()
        worker = FakeWorker()
        manager.worker = worker
        manager.active_job_id = job_id
        manager.active_cancel_requested = True
        manager.jobs_cache[job_id]["status"] = "running"
        manager._set_execution_receipt(
            job_id, "running", worker=worker, heartbeat_at=self.api["utc_now"]()
        )
        manager._on_worker_event(worker, {"type": "job_cancelled", "job_id": job_id})
        receipt = self.db.get_job(job_id)["execution_receipt"]
        self.assertEqual(receipt["status"], "cancelled")
        self.assertIsInstance(receipt["terminal_at"], str)

    def test_late_heartbeat_cannot_downgrade_terminal_receipt(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.selected_mode = "image"; manager.model_state = "ready"; manager.loaded_mode = "image"
        manager.db = self.db; manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        target = self.target()
        job_id = manager.submit(
            {"execution_target": target, "prompt": "receipt race", "params": {}},
            "receipt-race-key",
        )["job_id"]
        class Process:
            pid = 432
            def poll(self): return None
        class FakeWorker:
            mode = "image"
            instance_id = "5" * 32
            started_at = "2026-12-29T08:00:00+00:00"
            process = Process()
        worker = FakeWorker()
        manager.worker = worker
        manager._set_execution_receipt(job_id, "dispatching", worker=worker)
        manager._set_execution_receipt(job_id, "succeeded", worker=worker, terminal=True)
        terminal_at = self.db.get_job(job_id)["execution_receipt"]["terminal_at"]
        manager._set_execution_receipt(
            job_id, "running", worker=worker, heartbeat_at="2026-12-29T08:01:00+00:00"
        )
        receipt = self.db.get_job(job_id)["execution_receipt"]
        self.assertEqual(receipt["status"], "succeeded")
        self.assertEqual(receipt["terminal_at"], terminal_at)

    def test_malformed_receipt_without_worker_object_is_fenced_ambiguous(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.selected_mode = "image"; manager.model_state = "ready"; manager.loaded_mode = "image"
        manager.db = self.db; manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        target = self.target()
        job_id = manager.submit(
            {"execution_target": target, "prompt": "malformed receipt", "params": {}},
            "malformed-receipt-key",
        )["job_id"]
        job = self.db.get_job(job_id)
        job["execution_receipt"].pop("worker", None)
        self.db.update_job(job_id, execution_receipt=job["execution_receipt"])
        manager.jobs_cache[job_id]["execution_receipt"].pop("worker", None)
        receipt = manager._set_execution_receipt(job_id, "running")
        self.assertEqual(receipt["status"], "ambiguous")
        self.assertFalse(receipt["worker"]["alive"])

    def test_api_and_legacy_direct_submission_share_one_manager_queue(self):
        manager = self._submission_manager()
        self.api["MANAGER"] = manager
        handler = self.api["Handler"].__new__(self.api["Handler"])
        handler.path = "/api/jobs"
        handler._auth = lambda: True
        handler._body = lambda: {"mode": "image", "prompt": "from UI API", "params": {}}
        handler.headers = {"Idempotency-Key": "api-ui-key"}
        captured = {}
        handler._json = lambda data, status=200: captured.update(data=data, status=status)
        handler.do_POST()
        video_target = self.target(mode="video", operation="t2av", backend="diffusers")
        direct = manager.submit({"execution_target": video_target, "prompt": "direct Studio API", "params": {"generation_mode": "t2av"}}, "direct-key")
        self.assertEqual(captured["status"], 202)
        self.assertEqual(captured["data"]["job_id"], manager.task_queue.queue[0]["job_id"])
        self.assertEqual(manager.task_queue.qsize(), 2)
        self.assertEqual(manager.jobs_cache[direct["job_id"]]["execution_target"]["engine"], "kandinsky")

    def test_worker_attestation_event_reaches_read_only_manager_state(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock()
        manager.cv = threading.Condition(manager.lock)
        class FakeProcess: pid = 4321
        class FakeWorker: process = FakeProcess()
        manager.worker = FakeWorker()
        manager.loaded_model_attestation = {"schema_version": 1, "state": "unloaded", "failure_reasons": []}
        manager.model_state = "ready"; manager.loaded_mode = "image"; manager.model_detail = "ready"
        record = {"schema_version": 1, "state": "unverified", "failure_reasons": ["snapshot_not_proven_read_only_during_load"]}
        manager._on_worker_event(manager.worker, {"type": "runtime_attestation", "attestation": record})
        self.assertEqual(manager.get_runtime_attestation(), record)
        manager._on_worker_event(manager.worker, {"type": "unloaded"})
        self.assertEqual(manager.get_runtime_attestation(), record)

    def test_target_persisted_atomically_and_old_rows_migrate(self):
        # Create a pre-v1.3 schema and preserve its row through migration.
        import sqlite3
        self.api["DB_PATH"] = Path(self.temp.name) / "legacy.sqlite3"
        conn = sqlite3.connect(self.api["DB_PATH"])
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, mode TEXT NOT NULL, status TEXT NOT NULL, progress REAL NOT NULL DEFAULT 0, phase TEXT NOT NULL DEFAULT '', prompt TEXT NOT NULL DEFAULT '', params TEXT NOT NULL DEFAULT '{}', output_path TEXT, error TEXT, created_at TEXT NOT NULL, started_at TEXT, completed_at TEXT, elapsed_seconds REAL)")
        conn.execute("INSERT INTO jobs(id,mode,status,progress,phase,prompt,params,created_at) VALUES('old','image','completed',100,'done','old','{}','then')")
        conn.commit(); conn.close()
        self.db = self.api["Database"]()
        self.db = self.api["Database"]()  # second pass verifies idempotence
        with self.db.connect() as migrated:
            added = [row[1] for row in migrated.execute("PRAGMA table_info(jobs)") if row[1] in ("execution_target", "runtime_identity", "identity_verified", "idempotency_key", "request_hash", "request_json", "execution_receipt")]
        self.assertEqual(set(added), {"execution_target", "runtime_identity", "identity_verified", "idempotency_key", "request_hash", "request_json", "execution_receipt"})
        target = self.target()
        self.db.insert_job(self.job(target))
        stored = self.db.get_job("abc123")
        self.assertEqual(stored["execution_target"], target)
        self.assertEqual(self.db.get_job("old")["prompt"], "old")

    def test_explicit_target_is_independent_of_global_mode(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.selected_mode = "video"; manager.db = self.db
        manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        target = self.target()
        result = manager.submit({"execution_target": target, "prompt": "scoped", "params": {}}, "explicit-key")
        job_id = result["job_id"]
        self.assertEqual(self.db.get_job(job_id)["execution_target"], target)

    def test_mode_change_does_not_mutate_saved_target(self):
        target = self.target()
        self.db.insert_job(self.job(target))
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.selected_mode = "image"; manager.model_state = "unloaded"
        manager.loaded_mode = None; manager.switch_revision = 0; manager.task_queue = __import__("queue").Queue()
        manager.set_mode("video")
        self.assertEqual(self.db.get_job("abc123")["execution_target"], target)

    def test_rejects_mismatched_target_fields(self):
        for field, value in (("engine", "other"), ("model_id", "wrong"), ("revision", "floating"), ("operation_id", "invented"), ("backend", "native")):
            t = self.target(); t[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.api["validate_execution_target"](t, "image")
        t = self.target("video", "t2av", "diffusers"); t["revision"] = "wrong"
        with self.assertRaises(ValueError): self.api["validate_execution_target"](t, "video")

    def test_identity_saved_and_unknown_never_verified(self):
        target = self.target()
        actual = dict(target, dtype="bfloat16", package_versions={"torch": "x"})
        self.assertTrue(self.api["identity_verification"](target, actual))
        self.assertFalse(self.api["identity_verification"](target, {**actual, "revision": None}))
        self.db.insert_job(self.job(target))
        self.db.update_job("abc123", runtime_identity=actual, identity_verified=1)
        self.assertEqual(self.db.get_job("abc123")["runtime_identity"], actual)

    def test_mock_worker_event_is_persisted_and_verified(self):
        target = self.target()
        self.db.insert_job(self.job(target))
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        worker = object()
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.worker = worker; manager.db = self.db
        manager.jobs_cache = {"abc123": {"execution_target": target, "done": threading.Event()}}
        actual = dict(target, dtype="bfloat16", package_versions={"torch": "mock"})
        manager._on_worker_event(worker, {"type": "runtime_identity", "job_id": "abc123", "identity": actual})
        saved = self.db.get_job("abc123")
        self.assertEqual(saved["runtime_identity"], actual)
        self.assertTrue(saved["identity_verified"])

    def test_legacy_ui_submit_still_works(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.selected_mode = "image"; manager.db = self.db
        manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        result = manager.submit({"mode": "image", "prompt": "legacy UI", "params": {}}, "legacy-key")
        job_id = result["job_id"]
        saved = self.db.get_job(job_id)
        self.assertEqual(saved["execution_target"]["engine"], "hidream")
        self.assertEqual(manager.jobs_cache[job_id]["target_source"], "legacy")

    def test_status_metadata_and_errors_are_safe(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.active_job_id = None; manager.jobs_cache = {}
        manager.selected_mode = "image"; manager.loaded_mode = None; manager.model_state = "error"
        manager.model_detail = 'failed at "/srv/ai/generation/private/model"'; manager.last_error = "/srv/ai/generation/private/key"
        manager.task_queue = __import__("queue").Queue()
        original_gpu, original_ram = self.api["gpu_snapshot"], self.api["ram_snapshot"]
        self.api["gpu_snapshot"] = lambda: []; self.api["ram_snapshot"] = lambda: {}
        try:
            status = manager.status()
        finally:
            self.api["gpu_snapshot"], self.api["ram_snapshot"] = original_gpu, original_ram
        self.assertEqual(status["api_version"], "1.5")
        self.assertEqual(status["server_version"], "1.5")
        self.assertNotIn("/srv/ai/generation", status["model_detail"] + status["last_error"])


    def worker_case(self, mode, operation):
        worker_cls = self.worker_api["ModelWorker"]
        worker = worker_cls.__new__(worker_cls)
        worker.mode = mode
        if mode == "image":
            pinned = self.api["PINNED_TARGETS"]["image"]
            worker.runtime_identity = {"engine": pinned["engine"], "model_id": pinned["model_id"], "revision": pinned["revision"], "backend": "hidream", "dtype": "bfloat16", "package_versions": {"torch": "mock"}}
            target = {"engine": pinned["engine"], "model_id": pinned["model_id"], "revision": pinned["revision"], "operation_id": operation, "backend": "hidream"}
        else:
            pinned = self.api["PINNED_TARGETS"]["video"]
            backend = "diffusers" if operation in ("t2av", "i2av") else "native"
            worker.runtime_identity = {"engine": pinned["engine"], "model_id": pinned["model_id"], "revision": pinned["revision"], "backend": backend, "dtype": "bfloat16", "package_versions": {"torch": "mock"}}
            worker.kandinsky_backend = backend
            def ensure(selected):
                worker.kandinsky_backend = selected
            worker.ensure_kandinsky_backend = ensure
            target = {"engine": pinned["engine"], "model_id": pinned["model_id"], "revision": pinned["revision"], "operation_id": operation, "backend": backend}
        events = []
        self.worker_api["emit"] = lambda event_type, **fields: events.append({"type": event_type, **fields})
        calls = []
        worker.generate_image = lambda job_id, request: calls.append(("image", job_id)) or "mock-image"
        worker.generate_video = lambda job_id, request: calls.append(("video", job_id)) or "mock-video"
        request = {"prompt": "offline contract", "params": {}}
        if mode == "image":
            if operation == "image_edit": request["uploaded_paths"] = ["mock-reference"]
        else:
            request["params"]["generation_mode"] = operation
        return worker, target, request, events, calls

    def test_worker_matching_targets_pass_for_hidream_and_each_video_operation(self):
        cases = [("image", "text_to_image"), ("image", "image_edit")] + [("video", op) for op in ("t2av", "i2av", "first_last", "a2v", "v2a")]
        for mode, operation in cases:
            with self.subTest(mode=mode, operation=operation):
                worker, target, request, events, calls = self.worker_case(mode, operation)
                worker.generate("job1", request, target)
                self.assertEqual(len(calls), 1)
                self.assertEqual(events[0]["type"], "runtime_identity")
                self.assertEqual(events[0]["identity"]["operation_id"], operation)
                self.assertEqual(events[0]["identity"]["backend"], target["backend"])
                if mode == "video": self.assertEqual(worker.kandinsky_backend, target["backend"])

    def test_worker_heartbeat_is_bound_to_child_instance_and_job(self):
        api = self.worker_api
        previous_protocol = api["PROTOCOL"]
        previous_instance = api["WORKER_INSTANCE_ID"]
        stream = io.StringIO()
        api["PROTOCOL"] = stream
        api["WORKER_INSTANCE_ID"] = "e" * 32
        try:
            api["emit"](
                "worker_heartbeat", job_id="job-123",
                heartbeat_at="2026-12-29T08:00:00+00:00",
            )
        finally:
            api["PROTOCOL"] = previous_protocol
            api["WORKER_INSTANCE_ID"] = previous_instance
        event = json.loads(stream.getvalue())
        self.assertEqual(event["worker_instance_id"], "e" * 32)
        self.assertEqual(event["job_id"], "job-123")
        self.assertEqual(event["type"], "worker_heartbeat")

    def test_worker_mismatch_or_unknown_identity_fails_before_generation(self):
        cases = [("image", "text_to_image")] + [("video", op) for op in ("t2av", "i2av", "first_last", "a2v", "v2a")]
        required = ("engine", "model_id", "revision", "operation_id", "backend")
        for mode, operation in cases:
            for field in required:
                with self.subTest(mode=mode, operation=operation, field=field):
                    worker, target, request, events, calls = self.worker_case(mode, operation)
                    wrong = dict(target)
                    wrong[field] = "unknown-or-mismatched"
                    with self.assertRaises(RuntimeError): worker.generate("job1", request, wrong)
                    self.assertEqual(calls, [])
                    self.assertEqual(events[0]["type"], "runtime_identity")
                with self.subTest(mode=mode, operation=operation, missing_target_field=field):
                    worker, target, request, events, calls = self.worker_case(mode, operation)
                    missing = dict(target); missing.pop(field)
                    with self.assertRaises(RuntimeError): worker.generate("job1", request, missing)
                    self.assertEqual(calls, [])
            for field in ("engine", "model_id", "revision"):
                with self.subTest(mode=mode, operation=operation, missing_runtime_field=field):
                    worker, target, request, events, calls = self.worker_case(mode, operation)
                    worker.runtime_identity.pop(field, None)
                    with self.assertRaises(RuntimeError): worker.generate("job1", request, target)
                    self.assertEqual(calls, [])
            if mode == "video":
                with self.subTest(mode=mode, operation=operation, missing_selected_backend=True):
                    worker, target, request, events, calls = self.worker_case(mode, operation)
                    worker.ensure_kandinsky_backend = lambda _selected: setattr(worker, "kandinsky_backend", None)
                    with self.assertRaises(RuntimeError): worker.generate("job1", request, target)
                    self.assertEqual(calls, [])
            with self.subTest(mode=mode, operation=operation, unknown_operation=True):
                worker, target, request, events, calls = self.worker_case(mode, operation)
                if mode == "video": request["params"]["generation_mode"] = "unknown"
                else: request["uploaded_paths"] = ["mock-reference"]
                with self.assertRaises(RuntimeError): worker.generate("job1", request, target)
                self.assertEqual(calls, [])

    def test_video_submit_contract_accepts_each_role_and_backend(self):
        png = b"\x89PNG\r\n\x1a\n" + b"mock"
        wav = b"RIFF" + b"\x00\x00\x00\x00" + b"WAVE" + b"mock"
        webm = b"\x1a\x45\xdf\xa3" + b"mock"
        role_data = {"start_image": ("start.png", "image/png", png), "end_image": ("end.png", "image/png", png), "audio_input": ("input.wav", "audio/wav", wav), "video_input": ("input.webm", "video/webm", webm)}
        op_roles = {"t2av": (), "i2av": ("start_image",), "first_last": ("start_image", "end_image"), "a2v": ("audio_input",), "v2a": ("video_input",)}
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.selected_mode = "image"; manager.db = self.db
        manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        for operation, roles in op_roles.items():
            files = [{"name": role_data[r][0], "mime": role_data[r][1], "role": r, "data": base64.b64encode(role_data[r][2]).decode()} for r in roles]
            backend = "diffusers" if operation in ("t2av", "i2av") else "native"
            target = self.target("video", operation, backend)
            with self.subTest(operation=operation):
                result = manager.submit({"execution_target": target, "prompt": "offline", "params": {"generation_mode": operation}, "files": files}, "video-" + operation)
                job_id = result["job_id"]
                saved = self.db.get_job(job_id)
                self.assertEqual(saved["execution_target"], target)
                self.assertEqual(manager.jobs_cache[job_id]["request"]["uploaded_files"].keys(), set(roles))


    def test_video_operations_select_implemented_worker_backend_path(self):
        for operation in ("t2av", "i2av", "first_last", "a2v", "v2a"):
            with self.subTest(operation=operation):
                worker = self.worker_api["ModelWorker"].__new__(self.worker_api["ModelWorker"])
                calls = []; selected = []
                worker.ensure_kandinsky_backend = lambda backend: selected.append(backend)
                worker.generate_video_diffusers = lambda job_id, request: calls.append(("diffusers", job_id)) or "diffusers-output"
                worker.generate_video_native = lambda job_id, request: calls.append(("native", job_id)) or "native-output"
                result = worker.generate_video("job1", {"params": {"generation_mode": operation}})
                expected_backend = "diffusers" if operation in ("t2av", "i2av") else "native"
                self.assertEqual(selected, [expected_backend])
                self.assertEqual(calls, [(expected_backend, "job1")])
                self.assertTrue(result.endswith("output"))

    def test_worker_stdout_json_event_reaches_server_sqlite_and_rejects_mismatch(self):
        server_worker = self.api["PINNED_TARGETS"]["image"]
        target = {"engine": server_worker["engine"], "model_id": server_worker["model_id"], "revision": server_worker["revision"], "operation_id": "text_to_image", "backend": "hidream"}
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.model_state = "unloaded"; manager.loaded_mode = None; manager.active_job_id = None
        manager.db = self.db; manager.jobs_cache = {}
        ids = ("good123", "bad123")
        for job_id in ids:
            job = self.job(target); job["id"] = job_id
            self.db.insert_job(job)
            manager.jobs_cache[job_id] = {"execution_target": target, "status": "queued", "done": threading.Event()}
        handle = self.api["WorkerHandle"].__new__(self.api["WorkerHandle"])
        class MockProcess:
            def __init__(self, stream): self.stdout = stream
            def poll(self): return None
        handle.process = MockProcess(io.StringIO())
        handle.ready = threading.Event()
        handle.log_file = io.StringIO(); handle.on_event = manager._on_worker_event
        manager.worker = handle
        self.worker_api["PROTOCOL"] = io.StringIO()
        self.worker_api["emit"]("runtime_identity", job_id="good123", identity=dict(target, dtype="bfloat16", package_versions={"torch": "mock"}))
        self.worker_api["emit"]("runtime_identity", job_id="bad123", identity={**target, "revision": None, "dtype": "bfloat16"})
        handle.process.stdout = io.StringIO(self.worker_api["PROTOCOL"].getvalue())
        handle._read_stdout()
        self.assertTrue(self.db.get_job("good123")["identity_verified"])
        self.assertEqual(self.db.get_job("good123")["runtime_identity"]["engine"], "hidream")
        self.assertFalse(self.db.get_job("bad123")["identity_verified"])
        self.assertEqual(self.db.get_job("bad123")["status"], "failed")
        self.assertTrue(manager.jobs_cache["bad123"]["done"].is_set())

    def test_coordinator_dispatches_persisted_target_after_mode_change(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.cv = threading.Condition(manager.lock)
        manager.selected_mode = "image"; manager.model_state = "unloaded"; manager.loaded_mode = None
        manager.switch_revision = 0; manager.db = self.db; manager.jobs_cache = {}
        manager.task_queue = __import__("queue").Queue(); manager._stop = False
        manager.active_job_id = None; manager.active_done = None; manager.active_cancel_requested = False
        target = self.target()
        result = manager.submit({"execution_target": target, "prompt": "dispatch", "params": {}}, "dispatch-key")
        job_id = result["job_id"]
        manager.set_mode("video")
        manager._ensure_worker = lambda mode: setattr(manager, "worker_mode_seen", mode)
        sent = []
        class FakeWorker:
            instance_id = "1" * 32
            started_at = "2026-12-29T08:00:00+00:00"
            class Process:
                pid = 123
                def poll(self): return None
            process = Process()
            def send(self, payload):
                sent.append(payload)
                manager._on_worker_event(self, {"type": "job_started", "job_id": job_id, "started_at": "2026-12-29T08:00:01+00:00"})
                manager._on_worker_event(self, {"type": "job_completed", "job_id": job_id, "output_path": "/tmp/out.png"})
                manager._stop = True
        manager.worker = FakeWorker()
        manager._coordinator()
        self.assertEqual(manager.worker_mode_seen, "image")
        self.assertEqual(sent[0]["execution_target"], self.db.get_job(job_id)["execution_target"])
        self.assertEqual(sent[0]["execution_target"], target)
        receipt = self.db.get_job(job_id)["execution_receipt"]
        self.assertEqual(receipt["status"], "succeeded")
        self.assertEqual(receipt["provider_job_id"], job_id)
        self.assertEqual(receipt["operation_id"], target["operation_id"])
        self.assertEqual(receipt["worker"]["instance_id"], "1" * 32)

    def test_public_job_projection_exposes_identity_without_private_paths(self):
        target = self.target()
        actual = dict(target, dtype="bfloat16", package_versions={"torch": "mock"})
        raw = {"id": "abc123", "mode": "image", "status": "failed", "progress": 0, "phase": "failed", "prompt": "test", "created_at": "now", "completed_at": "now", "output_path": "/srv/ai/generation/outputs/secret-user-file.png", "error": 'FileNotFoundError: "/srv/ai/generation/private/model-file"', "execution_target": target, "runtime_identity": actual, "identity_verified": False}
        public = self.api["StudioManager"]._public_job(raw)
        self.assertEqual(public["execution_target"], target)
        self.assertEqual(public["runtime_identity"], actual)
        self.assertFalse(public["identity_verified"])
        self.assertNotIn("output_path", public)
        self.assertNotIn("/srv/ai/generation", public["error"])
        self.assertEqual(public["download_url"], "/api/jobs/abc123/file")

    def _submission_manager(self):
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.lock = threading.RLock(); manager.selected_mode = "image"; manager.db = self.db
        manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        return manager

    def test_idempotency_identical_retry_returns_original_without_second_queue_entry(self):
        manager = self._submission_manager()
        payload = {"mode": "image", "prompt": "retry", "params": {}}
        first = manager.submit(payload, "same-key")
        second = manager.submit(payload, "same-key")
        self.assertFalse(first["idempotent_replay"])
        self.assertTrue(second["idempotent_replay"])
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertEqual(second["status"], "queued")
        self.assertEqual(manager.task_queue.qsize(), 1)
        import hashlib
        expected_hash = hashlib.sha256(b'{"mode":"image","params":{},"prompt":"retry"}').hexdigest()
        with self.db.connect() as db:
            row = db.execute("SELECT COUNT(*),MIN(request_hash) FROM jobs WHERE idempotency_key='same-key'").fetchone()
            self.assertEqual(row[0], 1)
            self.assertEqual(row[1], expected_hash)

    def test_idempotency_changed_payload_conflicts_without_changing_job(self):
        manager = self._submission_manager()
        first = manager.submit({"mode": "image", "prompt": "before", "params": {}}, "fixed-key")
        with self.assertRaises(self.api["IdempotencyConflict"]):
            manager.submit({"mode": "image", "prompt": "after", "params": {}}, "fixed-key")
        stored = self.db.get_job(first["job_id"])
        self.assertEqual(stored["prompt"], "before")
        self.assertEqual(manager.task_queue.qsize(), 1)

    def test_concurrent_http_submissions_insert_and_queue_once(self):
        manager = self._submission_manager()
        self.api["MANAGER"] = manager
        payload = {"mode": "image", "prompt": "parallel", "params": {}}
        barrier = threading.Barrier(2)
        responses = []

        def request_once():
            handler = self.api["Handler"].__new__(self.api["Handler"])
            handler.path = "/api/jobs"
            handler.headers = {"Idempotency-Key": "parallel-key"}
            handler._auth = lambda: True
            def body():
                barrier.wait(timeout=5)
                return payload
            handler._body = body
            handler._json = lambda data, status=200: responses.append((data, status))
            handler.do_POST()

        threads = [threading.Thread(target=request_once) for _ in range(2)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=10)
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertEqual(len(responses), 2)
        self.assertEqual(sorted(status for _, status in responses), [200, 202])
        self.assertEqual(len({data["job_id"] for data, _ in responses}), 1)
        self.assertEqual(manager.task_queue.qsize(), 1)
        with self.db.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE idempotency_key='parallel-key'").fetchone()[0], 1)

    def test_separate_client_processes_converge_on_one_manager_admission_queue(self):
        manager = self._submission_manager()
        self.api["MANAGER"] = manager
        base_handler = self.api["Handler"]

        class TestHandler(base_handler):
            def _auth(self):
                return True

        server = ThreadingHTTPServer(("127.0.0.1", 0), TestHandler)
        server.daemon_threads = True
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        context = multiprocessing.get_context("fork")
        barrier = context.Barrier(2)
        responses = context.Queue()
        port = server.server_address[1]

        def client_submit():
            barrier.wait(timeout=5)
            request = Request(
                f"http://127.0.0.1:{port}/api/jobs",
                data=json.dumps({"mode": "image", "prompt": "process race", "params": {}}).encode(),
                headers={
                    "Content-Type": "application/json",
                    "Idempotency-Key": "process-parallel-key",
                },
                method="POST",
            )
            with urlopen(request, timeout=5) as response:
                responses.put((response.status, json.loads(response.read())))

        clients = [context.Process(target=client_submit) for _ in range(2)]
        try:
            for client in clients:
                client.start()
            for client in clients:
                client.join(timeout=10)
            self.assertTrue(all(client.exitcode == 0 for client in clients))
            received = [responses.get(timeout=2) for _ in clients]
        finally:
            server.shutdown()
            server.server_close()
            server_thread.join(timeout=2)
            for client in clients:
                if client.is_alive():
                    client.terminate()
                    client.join(timeout=2)
        self.assertEqual(sorted(status for status, _ in received), [200, 202])
        self.assertEqual(len({body["job_id"] for _, body in received}), 1)
        self.assertEqual(manager.task_queue.qsize(), 1)
        with self.db.connect() as db:
            count = db.execute(
                "SELECT COUNT(*) FROM jobs WHERE idempotency_key='process-parallel-key'"
            ).fetchone()[0]
        self.assertEqual(count, 1)

    def test_http_changed_payload_returns_409(self):
        manager = self._submission_manager()
        manager.submit({"mode": "image", "prompt": "original", "params": {}}, "http-conflict")
        self.api["MANAGER"] = manager
        handler = self.api["Handler"].__new__(self.api["Handler"])
        handler.path = "/api/jobs"; handler.headers = {"Idempotency-Key": "http-conflict"}
        handler._auth = lambda: True
        handler._body = lambda: {"mode": "invalid", "prompt": "changed", "params": {}}
        captured = {}
        handler._json = lambda data, status=200: captured.update(data=data, status=status)
        handler.do_POST()
        self.assertEqual(captured["status"], 409)
        self.assertEqual(manager.task_queue.qsize(), 1)

    def test_missing_or_invalid_idempotency_key_is_rejected(self):
        manager = self._submission_manager()
        with self.assertRaises(ValueError):
            manager.submit({"mode": "image", "prompt": "missing", "params": {}}, None)
        with self.assertRaises(ValueError):
            manager.submit({"mode": "image", "prompt": "invalid", "params": {}}, "bad key")
        self.assertEqual(manager.task_queue.qsize(), 0)

    def test_persisted_not_queued_job_is_recovered_after_restart(self):
        target = self.target()
        request = {"mode": "image", "prompt": "recover", "params": {}, "uploaded_paths": [], "uploaded_files": {}, "output_path": "/tmp/recovered.png", "execution_target": target}
        job = self.job(target)
        job["id"] = "recover1"
        inserted, _ = self.db.insert_idempotent_job(job, "recover-key", "a" * 64, request)
        self.assertTrue(inserted)
        # Reopening the database models restart before the in-memory queue put.
        restarted_db = self.api["Database"]()
        stored = restarted_db.get_job("recover1")
        self.assertEqual(stored["status"], "queued")
        manager = self.api["StudioManager"].__new__(self.api["StudioManager"])
        manager.db = restarted_db; manager.jobs_cache = {}; manager.task_queue = __import__("queue").Queue()
        manager._recover_persisted_jobs()
        self.assertEqual(manager.task_queue.get_nowait(), {"kind": "job", "job_id": "recover1"})
        self.assertEqual(manager.jobs_cache["recover1"]["request"], request)

    def test_ui_reuses_key_for_same_pending_request_and_refreshes_after_success(self):
        ui = (SERVER_PATH.parent / "index.html").read_text()
        self.assertIn("pendingJobSubmission.fingerprint!==requestFingerprint", ui)
        self.assertIn("{'Idempotency-Key':pendingJobSubmission.key}", ui)
        self.assertIn("pendingJobSubmission=null", ui)

    def test_loaded_object_attestation_verifies_only_complete_readback_and_manifest(self):
        root = Path(self.temp.name) / "HiDream-O1-Image"
        root.mkdir()
        (root / "config.json").write_text('{"model_type":"synthetic"}')
        (root / "weights.safetensors").write_bytes(b"tiny fake weights")
        revision = "a" * 40
        def fake_object(class_name):
            cls = type(class_name, (), {"__module__": "models.qwen3_vl_transformers" if class_name == "Qwen3VLForConditionalGeneration" else "transformers"})
            obj = cls()
            obj.name_or_path = str(root)
            obj.config = type("FakeConfig", (), {"_name_or_path": str(root), "_commit_hash": revision})()
            return obj
        before = self.attestation["snapshot_manifest"](root)
        self.assertEqual(before["tree_state_sha256"], self.attestation["snapshot_tree_state"](root))
        mount = {"mount_id": "test-mount", "read_only": True}
        record = self.attestation["make_attestation"](
            engine="hidream", model_id=root.name, revision=revision, backend="hidream",
            snapshot_root=root, manifest_before=before, manifest_after=before,
            mount_before=mount, mount_after=mount,
            objects={"model": self.attestation["object_readback"](fake_object("Qwen3VLForConditionalGeneration"), root),
                     "processor": self.attestation["object_readback"](fake_object("AutoProcessor"), root)},
            worker_pid=1234, worker_instance_id="fake-worker", loaded_at=1.0,
        )
        self.assertEqual(record["state"], "verified")
        self.assertEqual(record["snapshot"]["file_count"], 2)
        self.assertTrue(all("sha256" in item for item in record["snapshot"]["files"]))

    def test_loaded_object_attestation_fails_closed_for_unknown_or_mutated_evidence(self):
        root = Path(self.temp.name) / "HiDream-O1-Image"
        root.mkdir(); (root / "config.json").write_text("{}")
        before = self.attestation["snapshot_manifest"](root)
        (root / "config.json").write_text('{"changed":true}')
        after = self.attestation["snapshot_manifest"](root)
        record = self.attestation["make_attestation"](
            engine="hidream", model_id=root.name, revision="b" * 40, backend="hidream",
            snapshot_root=root, manifest_before=before, manifest_after=after,
            mount_before={"mount_id": "rw", "read_only": False},
            mount_after={"mount_id": "rw", "read_only": False}, objects={},
            worker_pid=1234, worker_instance_id="fake-worker", loaded_at=1.0,
        )
        self.assertEqual(record["state"], "unverified")
        self.assertIn("snapshot_manifest_changed_during_load", record["failure_reasons"])
        self.assertIn("snapshot_not_proven_read_only_during_load", record["failure_reasons"])
        self.assertIn("loaded_object_readback_unavailable", record["failure_reasons"])

    def test_worker_lifetime_lock_is_cooperative_and_fail_closed(self):
        lock_path = Path(self.temp.name) / "gpu1-worker.lock"
        self.worker_api["GPU1_LOCK_PATH"] = lock_path
        worker_class = self.worker_api["ModelWorker"]
        first = worker_class.__new__(worker_class); first.gpu1_lock_fd = None
        second = worker_class.__new__(worker_class); second.gpu1_lock_fd = None
        first._acquire_gpu1_lifetime_lock()
        try:
            with self.assertRaises(RuntimeError):
                second._acquire_gpu1_lifetime_lock()
        finally:
            first._release_gpu1_lifetime_lock()
        second._acquire_gpu1_lifetime_lock()
        second._release_gpu1_lifetime_lock()
        load_body = WORKER_PATH.read_text().split("    def load(self):", 1)[1].split("    def load_hidream", 1)[0]
        self.assertLess(load_body.index("_acquire_gpu1_lifetime_lock"), load_body.index("__import__(\"torch\")"))

    def test_worker_unload_releases_lifetime_lock_without_cuda(self):
        self.worker_api["GPU1_LOCK_PATH"] = Path(self.temp.name) / "unload-worker.lock"
        worker_class = self.worker_api["ModelWorker"]
        worker = worker_class.__new__(worker_class)
        worker.gpu1_lock_fd = None; worker.worker_instance_id = "fake-unload"
        worker.model = object(); worker.processor = object(); worker.pipe = object()
        worker.kandinsky_backend = "native"; worker.kandinsky_native = True
        class FakeCuda:
            @staticmethod
            def is_available(): return False
        worker.torch = type("FakeTorch", (), {"cuda": FakeCuda()})()
        worker._acquire_gpu1_lifetime_lock()
        worker.unload()
        self.assertIsNone(worker.gpu1_lock_fd)
        self.assertEqual(worker.runtime_attestation["state"], "unloaded")

if __name__ == "__main__":
    unittest.main()
