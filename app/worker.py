#!/usr/bin/env python3
"""One persistent, isolated model process for GPU1. Protocol is JSON-lines on stdout."""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
BASE = Path("/srv/ai/generation")
HIDREAM_REPO = BASE / "runtime/HiDream-O1-Image"
HIDREAM_MODEL = BASE / "models/HiDream-O1-Image"
KANDINSKY_MODEL = BASE / "models/Kandinsky-6.0-Lite-distill-5s-Diffusers"
KANDINSKY_REPO = BASE / "runtime/kandinsky-6"
STUDIO_CONFIG_DIR = BASE / "studio_panel/configs"
TRITON_CACHE_DIR = BASE / "studio_panel/data/triton-cache"
GPU1_LOCK_PATH = BASE / "studio_panel/data/gpu1-worker.lock"
TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)

PROTOCOL = sys.stdout
sys.stdout = sys.stderr
PROTOCOL_LOCK = threading.Lock()
WORKER_INSTANCE_ID = os.environ.get("STUDIO_WORKER_INSTANCE_ID", "")


def emit(event_type: str, **fields):
    payload = {"type": event_type, "time": time.time(), **fields}
    if WORKER_INSTANCE_ID:
        payload.setdefault("worker_instance_id", WORKER_INSTANCE_ID)
    with PROTOCOL_LOCK:
        PROTOCOL.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        PROTOCOL.flush()


class CancelledByUser(BaseException):
    pass


class ModelWorker:
    def __init__(self):
        self.torch = None
        self.model = None
        self.processor = None
        self.pipe = None
        self.kandinsky_native = False
        self.kandinsky_backend = None
        self.kandinsky_pipeline_module = None
        self.runtime_identity = None
        self.runtime_attestation = {"schema_version": 1, "state": "unloaded", "failure_reasons": []}
        self.worker_instance_id = uuid.uuid4().hex
        self.gpu1_lock_fd = None
        self.snapshot_manifest_cache = {}
        self.mode = MODE

    def _acquire_gpu1_lifetime_lock(self):
        """Cooperatively exclude other Studio Workers before importing torch."""
        import fcntl
        if self.gpu1_lock_fd is not None:
            return
        GPU1_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(GPU1_LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            os.close(fd)
            raise RuntimeError("Another Generation Studio Worker owns the cooperative GPU1 lifetime lock") from exc
        self.gpu1_lock_fd = fd

    def _release_gpu1_lifetime_lock(self):
        fd = self.gpu1_lock_fd
        self.gpu1_lock_fd = None
        if fd is None:
            return
        try:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _run_attested_loader(self, *, engine, model_id, revision, backend, snapshot_root, loader, loaded_objects):
        """Capture full snapshot manifests around one ordinary model load."""
        from attestation import _mount_evidence, make_attestation, object_readback, snapshot_manifest, snapshot_tree_state

        load_started_at = time.time()
        failures = []
        root_key = str(Path(snapshot_root).resolve())
        try:
            cached = self.snapshot_manifest_cache.get(root_key)
            current_state = snapshot_tree_state(snapshot_root) if cached else None
            manifest_before = cached if cached and cached.get("tree_state_sha256") == current_state else snapshot_manifest(snapshot_root)
        except Exception as exc:
            manifest_before = None
            failures.append("pre_load_manifest_failed:" + type(exc).__name__)
        try:
            mount_before = _mount_evidence(snapshot_root)
        except Exception as exc:
            mount_before = None
            failures.append("pre_load_mount_evidence_failed:" + type(exc).__name__)
        load_error = None
        try:
            loader()
        except BaseException as exc:
            load_error = exc
        loaded_at = time.time()
        try:
            state_after = snapshot_tree_state(snapshot_root)
        except Exception as exc:
            state_after = None
            failures.append("post_load_tree_state_failed:" + type(exc).__name__)
        try:
            mount_after = _mount_evidence(snapshot_root)
        except Exception as exc:
            mount_after = None
            failures.append("post_load_mount_evidence_failed:" + type(exc).__name__)
        evidence = {}
        for name, obj in loaded_objects().items():
            if obj is not None:
                try:
                    evidence[name] = object_readback(obj, snapshot_root)
                except Exception as exc:
                    evidence[name] = {"class": f"{type(obj).__module__}.{type(obj).__qualname__}", "readback_error": type(exc).__name__}
        record = make_attestation(
            engine=engine, model_id=model_id, revision=revision, backend=backend,
            snapshot_root=snapshot_root, manifest_before=manifest_before,
            manifest_after=None, mount_before=mount_before,
            mount_after=mount_after, objects=evidence, worker_pid=os.getpid(),
            worker_instance_id=self.worker_instance_id, loaded_at=loaded_at,
            extra_failures=failures + (["loader_failed:" + type(load_error).__name__] if load_error else []),
            state_after=state_after, load_started_at=load_started_at,
        )
        if manifest_before and state_after == manifest_before.get("tree_state_sha256"):
            self.snapshot_manifest_cache[root_key] = manifest_before
        else:
            self.snapshot_manifest_cache.pop(root_key, None)
        self.runtime_attestation = record
        emit("runtime_attestation", attestation=record)
        if load_error:
            raise load_error

    def verify_gpu1(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("این Worker باید دقیقاً یک GPU قابل مشاهده داشته باشد")
        name = torch.cuda.get_device_name(0)
        if "4090" not in name:
            raise RuntimeError(f"GPU قابل مشاهده RTX 4090 نیست: {name}")
        # CUDA_VISIBLE_DEVICES=1 maps physical GPU1 to logical cuda:0.
        try:
            import subprocess
            r = subprocess.run(
                ["/usr/bin/nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3,
            )
            lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            for line in lines:
                if line.startswith(str(os.getpid()) + ",") and "GPU-fb67943c-2af5-b05d-2781-ddb5cf4ab5d0" not in line:
                    raise RuntimeError("فرایند مدل به GPU فیزیکی مورد انتظار متصل نشده است")
        except FileNotFoundError:
            pass
        return name

    def load(self):
        self._acquire_gpu1_lifetime_lock()
        self.torch = __import__("torch")
        gpu_name = self.verify_gpu1()
        emit("loading", message=("در حال بارگذاری HiDream O1 روی GPU1" if self.mode == "image" else "در حال بارگذاری Kandinsky 6 روی GPU1"), gpu=gpu_name)
        if self.mode == "image":
            self.load_hidream()
        elif self.mode == "video":
            self.load_kandinsky()
        else:
            raise RuntimeError("حالت Worker ناشناخته است")
        self.verify_gpu1()
        emit("ready", message=("HiDream O1 آماده است" if self.mode == "image" else "Kandinsky 6 آماده است"), gpu=gpu_name)

    def load_hidream(self):
        hidream_revision = "0b0901d99f200389e138c61946af1185f5f49a13"
        self._run_attested_loader(
            engine="hidream", model_id="HiDream-O1-Image", revision=hidream_revision,
            backend="hidream", snapshot_root=HIDREAM_MODEL,
            loader=lambda: self._load_hidream_objects(hidream_revision),
            loaded_objects=lambda: {"model": self.model, "processor": self.processor},
        )

    def _load_hidream_objects(self, hidream_revision):
        if not (HIDREAM_REPO / "inference.py").is_file() or not (HIDREAM_MODEL / "config.json").is_file():
            raise RuntimeError("فایل‌های HiDream در مسیر مصوب پیدا نشدند")
        if not (HIDREAM_MODEL / f".cache/huggingface/trees/{hidream_revision}.json").is_file():
            raise RuntimeError("Metadata مربوط به Revision مصوب HiDream پیدا نشد؛ بارگذاری متوقف شد")
        source = (HIDREAM_REPO / "models/pipeline.py").read_text(encoding="utf-8")
        if '"use_flash_attn": False,' not in source:
            raise RuntimeError("اصلاح SDPA در pipeline.py وجود ندارد؛ بارگذاری متوقف شد")
        sys.path.insert(0, str(HIDREAM_REPO))
        from transformers import AutoProcessor
        from models.qwen3_vl_transformers import Qwen3VLForConditionalGeneration
        from models import pipeline as hidream_pipeline
        self.processor = AutoProcessor.from_pretrained(str(HIDREAM_MODEL), local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(HIDREAM_MODEL), torch_dtype=self.torch.bfloat16,
            device_map="cuda", local_files_only=True,
        ).eval()
        self.runtime_identity = {"engine": "hidream", "model_id": "HiDream-O1-Image", "revision": hidream_revision, "backend": "hidream", "dtype": "bfloat16", "package_versions": self.package_versions(("torch", "transformers", "accelerate"))}
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        tokenizer.boi_token = "<|boi_token|>"
        tokenizer.bor_token = "<|bor_token|>"
        tokenizer.eor_token = "<|eor_token|>"
        tokenizer.bot_token = "<|bot_token|>"
        tokenizer.tms_token = "<|tms_token|>"
        self.hidream_pipeline = hidream_pipeline

    def _release_kandinsky_backend(self):
        """Release the current Kandinsky backend before loading the other one."""
        if self.pipe is not None:
            from attestation import unloaded_attestation
            self.runtime_attestation = unloaded_attestation(os.getpid(), self.worker_instance_id, time.time())
            emit("runtime_attestation", attestation=self.runtime_attestation)
        old_pipe = self.pipe
        self.pipe = None
        self.kandinsky_native = False
        self.kandinsky_backend = None
        del old_pipe
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()

    def _assert_gpu1_load_headroom(self):
        free_bytes, _total_bytes = self.torch.cuda.mem_get_info(0)
        free_gib = free_bytes / (1024 ** 3)
        if free_gib < 20.0:
            raise RuntimeError(
                f"GPU1 برای بارگذاری Kandinsky فضای کافی ندارد: {free_gib:.2f} GiB آزاد است؛ "
                "برای جلوگیری از تداخل، بارگذاری متوقف شد."
            )

    def load_kandinsky(self):
        """Load the exact Diffusers pipeline used by the successful standalone T2AV/I2AV tests."""
        revision = "4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81"
        self._run_attested_loader(
            engine="kandinsky", model_id="Kandinsky-6.0-Lite-distill-5s-Diffusers",
            revision=revision, backend="diffusers", snapshot_root=KANDINSKY_MODEL,
            loader=lambda: self._load_kandinsky_diffusers(revision),
            loaded_objects=lambda: {"pipeline": self.pipe},
        )

    def _load_kandinsky_diffusers(self, revision):
        if not (KANDINSKY_MODEL / "model_index.json").is_file():
            raise RuntimeError("فایل‌های Diffusers Kandinsky در مسیر محلی پیدا نشدند")
        if not (KANDINSKY_MODEL / f".cache/huggingface/trees/{revision}.json").is_file():
            raise RuntimeError("Metadata مربوط به Revision مصوب Kandinsky پیدا نشد")
        self._assert_gpu1_load_headroom()
        from diffusers import Kandinsky6TI2VAPipeline
        self.pipe = Kandinsky6TI2VAPipeline.from_pretrained(
            str(KANDINSKY_MODEL),
            torch_dtype=self.torch.bfloat16,
            local_files_only=True,
        )
        self.pipe.transformer.set_attention_backend("native")
        self.pipe.enable_model_cpu_offload()
        self.pipe.vae.enable_tiling()
        self.kandinsky_backend = "diffusers"
        self.runtime_identity = {"engine": "kandinsky", "model_id": "Kandinsky-6.0-Lite-distill-5s-Diffusers", "revision": revision, "backend": "diffusers", "dtype": "bfloat16", "package_versions": self.package_versions(("torch", "diffusers", "transformers"))}
        self.kandinsky_native = False
        emit(
            "model_info",
            engine="diffusers",
            attention="native-sdpa",
            offload="model-cpu-offload",
            dtype="bfloat16",
            checkpoint_revision=revision,
            supported_modes=["t2av", "i2av"],
        )

    def ensure_kandinsky_backend(self, target: str):
        if target not in ("diffusers", "native"):
            raise ValueError(f"Unknown Kandinsky backend: {target}")
        if self.pipe is not None and getattr(self, "kandinsky_backend", None) == target:
            return
        self._release_kandinsky_backend()
        self._assert_gpu1_load_headroom()
        if target == "diffusers":
            self.load_kandinsky()
        else:
            self._load_kandinsky_native()

    def _load_kandinsky_native(self):
        """Load the pinned native Kandinsky pipeline, not the limited Diffusers wrapper.

        The native pipeline is required for first+last-frame, audio-to-video and
        video-to-audio conditioning. All checkpoint paths are absolute local paths;
        offline mode prevents a Hub fallback or an unapproved download.
        """
        kandinsky_revision = "4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81"
        self._run_attested_loader(
            engine="kandinsky", model_id="Kandinsky-6.0-Lite-distill-5s-Diffusers",
            revision=kandinsky_revision, backend="native", snapshot_root=KANDINSKY_MODEL,
            loader=lambda: self._load_kandinsky_native_objects(kandinsky_revision),
            loaded_objects=lambda: {"pipeline": self.pipe},
        )

    def _load_kandinsky_native_objects(self, kandinsky_revision):
        if not (KANDINSKY_MODEL / f".cache/huggingface/trees/{kandinsky_revision}.json").is_file():
            raise RuntimeError("Metadata مربوط به Revision مصوب Kandinsky پیدا نشد؛ بارگذاری متوقف شد")
        required = {
            "transformer weights": KANDINSKY_MODEL / "transformer/diffusion_pytorch_model.safetensors",
            "video VAE config": KANDINSKY_MODEL / "vae/config.json",
            "video VAE weights": KANDINSKY_MODEL / "vae/diffusion_pytorch_model.safetensors",
            "Qwen config": KANDINSKY_MODEL / "text_encoder/config.json",
            "Qwen weights": KANDINSKY_MODEL / "text_encoder/model.safetensors",
            "CLIP config": KANDINSKY_MODEL / "text_encoder_2/config.json",
            "CLIP weights": KANDINSKY_MODEL / "text_encoder_2/model.safetensors",
            "audio VAE weights": KANDINSKY_MODEL / "audio_vae/diffusion_pytorch_model.safetensors",
            "vocoder weights": KANDINSKY_MODEL / "vocoder/diffusion_pytorch_model.safetensors",
            "vocoder config": KANDINSKY_MODEL / "vocoder/config.json",
            "tokenizer": KANDINSKY_MODEL / "tokenizer/tokenizer.json",
            "CLIP tokenizer": KANDINSKY_MODEL / "tokenizer_2/tokenizer.json",
        }
        missing = [label for label, path in required.items() if not path.is_file()]
        # Qwen text encoder may be stored as a single file or sharded Safetensors.
        qwen_index = KANDINSKY_MODEL / "text_encoder/model.safetensors.index.json"
        if not (KANDINSKY_MODEL / "text_encoder/model.safetensors").is_file() and qwen_index.is_file():
            missing = [item for item in missing if item != "Qwen weights"]
        if missing:
            raise RuntimeError("اجزای لازم Pipeline بومی Kandinsky در Checkpoint محلی ناقص‌اند: " + ", ".join(missing))
        if not KANDINSKY_REPO.joinpath("kandinsky/pipeline/factory.py").is_file():
            raise RuntimeError("سورس بومی Kandinsky در مسیر مصوب پیدا نشد")

        import yaml
        from kandinsky.pipeline.config import load_config
        from kandinsky.pipeline.factory import get_pipeline

        # Compose the official RTX 4090 + Lite Distilled presets, then resolve
        # every component directly into the already-downloaded Diffusers snapshot.
        # Absolute paths make bind_checkpoint_paths skip HF snapshot_download.
        cfg = load_config(["rtx-4090", "lite-distill"])
        resolved_paths = cfg.paths.model_copy(update={
            "dit": str(KANDINSKY_MODEL / "transformer/diffusion_pytorch_model.safetensors"),
            "vae": str(KANDINSKY_MODEL / "vae"),
            "qwen": str(KANDINSKY_MODEL / "text_encoder"),
            "clip": str(KANDINSKY_MODEL / "text_encoder_2"),
        })
        resolved_audio = cfg.audio_vae.model_copy(update={
            "tod_vae_ckpt": str(KANDINSKY_MODEL / "audio_vae"),
            "need_vae_encoder": True,
            "need_vae_decoder": True,
        })
        resolved_vocoder = cfg.vocoder.model_copy(update={"ckpt": str(KANDINSKY_MODEL / "vocoder")})
        cfg = cfg.model_copy(update={
            "paths": resolved_paths,
            "audio_vae": resolved_audio,
            "vocoder": resolved_vocoder,
        })

        STUDIO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        config_path = STUDIO_CONFIG_DIR / "kandinsky-lite-native.yaml"
        config_path.write_text(
            yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        # Explicitly avoid SageAttention/nvcc and use the isolated module-offload
        # implementation already installed in the Kandinsky venv.
        self.pipe = get_pipeline(
            str(config_path),
            device="cuda",
            attention_engine="sdpa",
            cache_mode="none",
            offload_strategy="module",
        )
        self.kandinsky_pipeline_module = __import__(
            "kandinsky.pipeline.pipeline", fromlist=["denoising_progress"]
        )
        self.kandinsky_native = True
        self.kandinsky_backend = "native"
        self.runtime_identity = {"engine": "kandinsky", "model_id": "Kandinsky-6.0-Lite-distill-5s-Diffusers", "revision": kandinsky_revision, "backend": "native", "dtype": "bfloat16", "package_versions": self.package_versions(("torch", "kandinsky"))}
        emit(
            "model_info",
            engine="native",
            attention="sdpa",
            offload="module",
            dtype="bfloat16",
            checkpoint_revision="4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81",
        )

    @staticmethod
    def package_versions(names):
        from importlib.metadata import PackageNotFoundError, version
        result = {}
        for name in names:
            try:
                result[name] = version(name)
            except PackageNotFoundError:
                result[name] = None
        return result

    def generate(self, job_id: str, request: dict, execution_target: dict):
        start = time.monotonic()
        if self.mode == "video":
            operation = str((request.get("params") or {}).get("generation_mode", "t2av"))
            self.ensure_kandinsky_backend("diffusers" if operation in ("t2av", "i2av") else "native")
        actual = dict(self.runtime_identity or {})
        actual["operation_id"] = (str((request.get("params") or {}).get("generation_mode", "t2av")) if self.mode == "video" else ("image_edit" if request.get("uploaded_paths") else "text_to_image"))
        actual["backend"] = getattr(self, "kandinsky_backend", "hidream") if self.mode == "video" else "hidream"
        emit("runtime_identity", job_id=job_id, identity=actual)
        required = ("engine", "model_id", "revision", "operation_id", "backend")
        if any(not actual.get(k) or actual.get(k) != execution_target.get(k) for k in required):
            raise RuntimeError("Loaded runtime identity does not match the persisted execution target")
        emit("job_started", job_id=job_id, phase="آماده‌سازی درخواست", started_at=time.time())
        if self.mode == "image":
            result = self.generate_image(job_id, request)
        else:
            result = self.generate_video(job_id, request)
        elapsed = round(time.monotonic() - start, 2)
        emit("job_completed", job_id=job_id, output_path=result, elapsed_seconds=elapsed, phase="فایل خروجی ذخیره شد")

    def generate_image(self, job_id: str, request: dict):
        import json as jsonlib
        params = request.get("params") or {}
        prompt = str(request.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("پرامپت تصویر خالی است")
        paths = request.get("uploaded_paths") or []
        if len(paths) > 6:
            raise ValueError("حداکثر ۶ تصویر مرجع پشتیبانی می‌شود")
        model_type = str(params.get("model_type", "full"))
        if model_type not in ("full", "dev"):
            raise ValueError("نوع مدل HiDream نامعتبر است")
        width = int(params.get("width", 2048))
        height = int(params.get("height", 2048))
        if width < 512 or height < 512 or width > 2048 or height > 2048 or width % 32 or height % 32:
            raise ValueError("ابعاد HiDream باید بین 512 تا 2048 و مضرب 32 باشند")
        seed = int(params.get("seed", -1))
        if seed < 0:
            seed = int.from_bytes(os.urandom(4), "little") & 0x7fffffff
        guidance = float(params.get("guidance_scale", 5.0))
        shift = float(params.get("shift", 3.0))
        keep_aspect = bool(params.get("keep_original_aspect", False))
        layout = params.get("layout_bboxes") or None
        if layout:
            # Validate JSON early; official loader accepts a JSON string or file path.
            jsonlib.loads(layout)
        if model_type == "full":
            steps, guidance_value, shift_value, timesteps, scheduler = 50, guidance, shift, None, "default"
            extra = {}
        else:
            steps, guidance_value, shift_value, timesteps = 28, 0.0, 1.0, self.hidream_pipeline.DEFAULT_TIMESTEPS
            editing_scheduler = str(params.get("editing_scheduler", "flow_match"))
            if editing_scheduler not in ("flow_match", "flash"):
                raise ValueError("Editing scheduler نامعتبر است")
            scheduler = "flow_match" if len(paths) == 1 and editing_scheduler == "flow_match" else "flash"
            extra = {
                "noise_scale_start": float(params.get("noise_scale_start", 7.5)),
                "noise_scale_end": float(params.get("noise_scale_end", 7.5)),
                "noise_clip_std": float(params.get("noise_clip_std", 2.5)),
            }
        output = Path(request["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)

        def progress(step, total, _preview):
            emit("progress", job_id=job_id, step=int(step) + 1, total_steps=int(total),
                 progress=round((int(step) + 1) * 100 / max(1, int(total)), 1),
                 phase=f"تولید تصویر · گام {int(step)+1} از {int(total)}")

        image = self.hidream_pipeline.generate_image(
            model=self.model,
            processor=self.processor,
            prompt=prompt,
            ref_image_paths=paths,
            height=height,
            width=width,
            num_inference_steps=steps,
            guidance_scale=guidance_value,
            shift=shift_value,
            timesteps_list=timesteps,
            scheduler_name=scheduler,
            seed=seed,
            keep_original_aspect=keep_aspect,
            layout_bboxes=layout,
            callback=progress,
            **extra,
        )
        image.save(output)
        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=99.5, phase="ذخیره و اعتبارسنجی PNG")
        from PIL import Image
        with Image.open(output) as im:
            im.verify()
        with Image.open(output) as im:
            emit("image_metadata", job_id=job_id, width=im.width, height=im.height, seed=seed)
        return str(output)

    def generate_video(self, job_id: str, request: dict):
        """Use the proven Diffusers route for T2AV/I2AV and native route for advanced modes."""
        params = request.get("params") or {}
        mode = str(params.get("generation_mode", "t2av"))
        if mode in ("t2av", "i2av"):
            self.ensure_kandinsky_backend("diffusers")
            return self.generate_video_diffusers(job_id, request)
        if mode in ("first_last", "a2v", "v2a"):
            self.ensure_kandinsky_backend("native")
            return self.generate_video_native(job_id, request)
        raise ValueError("حالت تولید ویدئو نامعتبر است")

    def generate_video_diffusers(self, job_id: str, request: dict):
        """Known-good Diffusers path, matching the successful standalone validation."""
        import inspect
        from PIL import Image
        from diffusers.utils import encode_video

        params = request.get("params") or {}
        prompt = str(request.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("پرامپت ویدئو خالی است")
        mode = str(params.get("generation_mode", "t2av"))
        if mode not in ("t2av", "i2av"):
            raise ValueError("Diffusers در این پنل فقط T2AV و I2AV را اجرا می‌کند")

        speech_text = str(params.get("speech_text", "")).strip()
        speech_enabled = bool(params.get("speech_enabled", False))
        audio_description = str(params.get("audio_description", "")).strip()
        if speech_enabled and not speech_text:
            raise ValueError("برای تولید گفتار، متن گفتار را وارد کنید")
        if speech_enabled:
            prompt += f"\nThe visible speaker clearly says <S>{speech_text}<E>."
        if audio_description:
            prompt += f"\n<AUDCAP>{audio_description}<ENDAUDCAP>"

        width = int(params.get("width", 864))
        height = int(params.get("height", 480))
        if width < 432 or height < 432 or width > 1280 or height > 1280 or width % 16 or height % 16:
            raise ValueError("ابعاد ویدئو باید مضرب ۱۶ و در محدوده 432 تا 1280 باشند")
        duration = int(params.get("duration_seconds", 5))
        if duration < 1 or duration > 5:
            raise ValueError("مدت Kandinsky Lite باید بین ۱ تا ۵ ثانیه باشد")
        fps = float(params.get("fps", 24))
        if fps not in (12.0, 15.0, 20.0, 24.0, 30.0):
            raise ValueError("FPS مجاز: 12، 15، 20، 24 یا 30")

        # Kandinsky's temporal VAE needs 1 + 4*k frames. This preserves the
        # previously validated 121-frame / 5s / 24fps configuration.
        num_frames = 1 + round((duration * fps) / 4.0) * 4
        steps = int(params.get("steps", 10))
        if steps < 1 or steps > 50:
            raise ValueError("Steps باید بین 1 و 50 باشد؛ پیش‌فرض Lite Distilled برابر 10 است")
        guidance = 1.0  # PiFlow distilled checkpoint requires CFG scale 1.0.

        uploads = request.get("uploaded_files") or {}
        image = None
        if mode == "i2av":
            image_path = uploads.get("start_image")
            if not image_path or not Path(image_path).is_file():
                raise ValueError("برای I2AV تصویر آغازین لازم است")
            image = Image.open(image_path).convert("RGB")
        elif uploads:
            raise ValueError("T2AV به فایل ورودی نیاز ندارد")

        seed = int(params.get("seed", -1))
        generator = None
        if seed >= 0:
            generator = self.torch.Generator(device="cuda").manual_seed(seed)

        output = Path(request["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)

        def callback_on_step_end(_pipe, step_index, _timestep, callback_kwargs):
            emit(
                "progress", job_id=job_id,
                step=int(step_index) + 1, total_steps=steps,
                progress=round((int(step_index) + 1) * 90 / steps, 1),
                phase=f"تولید Kandinsky با Diffusers · گام {int(step_index)+1} از {steps}",
            )
            return callback_kwargs

        call_parameters = inspect.signature(self.pipe.__call__).parameters
        kwargs = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "sample_audio": True,
            # Keep Qwen expansion off by default. It caused the observed Triton
            # cache and I2AV VRAM failures; I2AV never uses that extra vision pass.
            "expand_prompts": bool(params.get("expand_prompts", False)) and mode == "t2av",
        }
        if "frame_rate" in call_parameters:
            kwargs["frame_rate"] = fps
        elif fps != 24.0:
            raise ValueError("این نسخه Diffusers فقط FPS پیش‌فرض 24 را پشتیبانی می‌کند")
        if "max_sequence_length" in call_parameters:
            kwargs["max_sequence_length"] = int(params.get("max_sequence_length", 1024))
        if "callback_on_step_end" not in call_parameters:
            raise RuntimeError("نسخه Diffusers نصب‌شده callback پیشرفت مرحله‌ای Kandinsky را ارائه نمی‌کند")
        kwargs["callback_on_step_end"] = callback_on_step_end
        if image is not None:
            kwargs["image"] = image
        if generator is not None:
            kwargs["generator"] = generator

        emit("progress", job_id=job_id, step=0, total_steps=steps, progress=2,
             phase="آماده‌سازی ورودی‌ها و انتقال مؤلفه‌های لازم به GPU1")
        started = time.monotonic()
        result = self.pipe(**kwargs)
        self.torch.cuda.synchronize()
        elapsed = round(time.monotonic() - started, 2)

        frames = result.frames[0]
        if len(frames) != num_frames:
            raise RuntimeError(f"تعداد فریم غیرمنتظره است: {len(frames)} به‌جای {num_frames}")
        audio_output = getattr(result, "audio", None)
        if audio_output is None:
            raise RuntimeError("مدل صدای همگام تولید نکرد")

        try:
            audio_count = len(audio_output)
        except TypeError as exc:
            raise RuntimeError(
                "ساختار خروجی صوتی مدل قابل بررسی نیست"
            ) from exc

        if audio_count == 0 or audio_output[0] is None:
            raise RuntimeError("مدل صدای همگام تولید نکرد")

        audio = audio_output[0]
        sample_rate = int(self.pipe.audio_sample_rate)
        if sample_rate != 44100:
            raise RuntimeError(f"نرخ نمونه‌برداری صوت غیرمنتظره است: {sample_rate}")

        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=94,
             phase="در حال رمزگذاری MP4 و صدای همگام")
        encode_video(
            frames, fps=fps, output_path=str(output),
            audio=audio[None], audio_sample_rate=sample_rate,
        )
        if not output.is_file() or output.stat().st_size < 20000:
            raise RuntimeError("فایل MP4 خروجی معتبر نیست")

        import av
        frame_count = 0
        with av.open(str(output)) as container:
            video_stream = next((s for s in container.streams if s.type == "video"), None)
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if video_stream is None or audio_stream is None:
                raise RuntimeError("MP4 باید هم ترک تصویر و هم ترک صدا داشته باشد")
            audio_rate = getattr(audio_stream, "rate", None) or getattr(audio_stream.codec_context, "sample_rate", None)
            if int(audio_rate or 0) != 44100:
                raise RuntimeError(f"نرخ صدای MP4 باید 44100Hz باشد؛ دریافت شد: {audio_rate}")
            for _frame in container.decode(video=0):
                frame_count += 1
            video_width, video_height = video_stream.width, video_stream.height
        if frame_count != num_frames:
            raise RuntimeError(f"تعداد فریم MP4 نامعتبر است: {frame_count} به‌جای {num_frames}")

        emit(
            "video_metadata", job_id=job_id,
            width=video_width, height=video_height, fps=fps,
            duration_seconds=round(frame_count / fps, 3), frames=frame_count,
            has_audio=True, audio_sample_rate=sample_rate, steps=steps,
            guidance=guidance, seed=seed, generation_mode=mode,
            backend="diffusers",
            vram_allocated_gib=round(self.torch.cuda.memory_allocated(0) / 1024**3, 3),
            vram_reserved_gib=round(self.torch.cuda.memory_reserved(0) / 1024**3, 3),
            elapsed_seconds=elapsed,
        )
        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=99,
             phase="فایل ویدئو و صدای خروجی اعتبارسنجی شد")
        del result, frames, audio, image
        gc.collect()
        self.torch.cuda.empty_cache()
        return str(output)

    def generate_video_native(self, job_id: str, request: dict):
        """Generate with the official native Kandinsky API and all supported modes."""
        import math
        import av
        from PIL import Image
        import importlib
        pipeline_module = importlib.import_module("kandinsky.pipeline.pipeline")
        from kandinsky.core.components.beautifier import NullBeautifier

        params = request.get("params") or {}
        prompt = str(request.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("پرامپت ویدئو خالی است")

        mode = str(params.get("generation_mode", "t2av"))
        supported_modes = {"t2av", "i2av", "first_last", "a2v", "v2a"}
        if mode not in supported_modes:
            raise ValueError("حالت تولید ویدئو نامعتبر است؛ حالت‌های این Checkpoint: T2AV، I2AV، First/Last، A2V و V2A")

        uploads = request.get("uploaded_files") or {}
        if not isinstance(uploads, dict):
            raise ValueError("ساختار ورودی‌های رسانه‌ای نامعتبر است")

        def require_upload(role: str) -> str:
            value = uploads.get(role)
            if not value or not Path(value).is_file():
                raise ValueError(f"فایل ورودی لازم برای این حالت انتخاب نشده است: {role}")
            return str(value)

        first_image = last_image = audio_path = video_path = None
        image_input = None
        if mode == "i2av":
            first_image = require_upload("start_image")
            image_input = first_image
        elif mode == "first_last":
            first_image = require_upload("start_image")
            last_image = require_upload("end_image")
            image_input = [[first_image, last_image]]
        elif mode == "a2v":
            audio_path = require_upload("audio_input")
        elif mode == "v2a":
            video_path = require_upload("video_input")

        # The audio description is a separate UI field, encoded using the
        # native Kandinsky audio-caption tags expected by Qwen beautification.
        audio_description = str(params.get("audio_description", "")).strip()
        speech_text = str(params.get("speech_text", "")).strip()
        if "speech_enabled" in params and not bool(params.get("speech_enabled")):
            speech_text = ""
        # This approved Lite Distilled checkpoint uses PiFlow, whose native
        # Generation contract requires the audio modality to be enabled.
        # A2V holds the uploaded source audio; the other modes synthesize audio.
        sample_audio = True
        if speech_text and mode == "a2v":
            raise ValueError("در حالت A2V گفتار از فایل صوتی ورودی گرفته می‌شود؛ متن گفتار جداگانه پشتیبانی نمی‌شود")
        if speech_text:
            prompt += f"\nThe visible speaker says: <S>{speech_text}<E>."
        if audio_description and mode != "a2v":
            prompt += f"\n<AUDCAP>{audio_description}<ENDAUDCAP>"
        if mode == "a2v" and audio_description:
            raise ValueError("در حالت A2V صدای ورودی منبع صوت است؛ توضیح صوت پس‌زمینه جداگانه قابل اعمال نیست")

        width = int(params.get("width", 864))
        height = int(params.get("height", 480))
        if width < 432 or height < 432 or width > 1280 or height > 1280 or width % 16 or height % 16:
            raise ValueError("ابعاد ویدئو باید مضرب ۱۶ و در محدوده 432 تا 1280 باشند")
        duration = int(params.get("duration_seconds", 5))
        if duration < 1 or duration > 5:
            raise ValueError("مدت Kandinsky Lite باید بین ۱ تا ۵ ثانیه باشد")
        fps = int(params.get("fps", 24))
        if fps not in (12, 15, 20, 24, 30):
            raise ValueError("FPS مجاز: 12، 15، 20، 24 یا 30")
        # Native temporal layout emits 1 + 4*k frames. Derive latent length
        # from duration and FPS and set the pipeline's mux/input frame rate.
        latent_frames = max(2, int(math.ceil((duration * fps) / 4.0)) + 1)
        actual_frames = (latent_frames - 1) * 4 + 1
        steps = int(params.get("steps", 10))
        if steps < 1 or steps > 50:
            raise ValueError("Steps باید بین 1 تا 50 باشد؛ مقدار پیش‌فرض مدل Distilled برابر 10 است")
        # PiFlow has no classifier-free guidance path. The native checkpoint
        # config validator requires guidance_weight=1.0, but the PiFlow loop
        # does not apply CFG; this value is therefore a compatibility constant.
        guidance = 1.0
        seed = int(params.get("seed", -1))
        if seed < 0:
            seed = int.from_bytes(os.urandom(4), "little") & 0x7fffffff
        negative = str(params.get("negative_prompt", "")).strip()
        # The Qwen25 beautifier has official T2AV/I2AV prompt templates, but
        # its installed implementation does not inspect conditioning audio or
        # video inputs. Avoid misleading rewrites for A2V and V2A.
        # The official two-reference mode rewriter only receives the first image;
        # keep it disabled so it cannot invent a transition that contradicts the last frame.
        expand_prompts = bool(params.get("expand_prompts", False)) and mode not in ("a2v", "v2a")
        max_sequence_length = int(params.get("max_sequence_length", 1024))
        if max_sequence_length not in (512, 768, 1024):
            raise ValueError("حد طول متن باید 512، 768 یا 1024 باشد")
        # The Lite Distilled native checkpoint uses PiFlow. Its sampler reads
        # these values from PiFlowConfig (scheduler_scale is not the active shift
        # when a PiFlowConfig is present), so expose the real native controls.
        piflow_shift = float(params.get("piflow_shift", 5.0))
        piflow_eps = float(params.get("piflow_eps", 1e-6))
        final_step_size_scale = float(params.get("final_step_size_scale", 0.5))
        num_policy_substeps = int(params.get("num_policy_substeps", 128))
        if not 0.1 <= piflow_shift <= 20.0:
            raise ValueError("PiFlow Shift باید بین 0.1 و 20 باشد")
        if not 1e-8 <= piflow_eps <= 1e-3:
            raise ValueError("PiFlow Epsilon باید بین 1e-8 و 1e-3 باشد")
        if not 0.05 <= final_step_size_scale <= 1.0:
            raise ValueError("Final Step Size Scale باید بین 0.05 و 1 باشد")
        if not 1 <= num_policy_substeps <= 512:
            raise ValueError("PiFlow Policy Substeps باید بین 1 و 512 باشد")
        self.pipe.piflow_conf = self.pipe.piflow_conf.model_copy(update={
            "shift": piflow_shift,
            "eps": piflow_eps,
            "final_step_size_scale": final_step_size_scale,
            "num_policy_substeps": num_policy_substeps,
        })

        output = Path(request["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)

        # Native Qwen2.5 beautifier understands <S>...</S> speech markers and
        # <AUDCAP>...</ENDAUDCAP> sound descriptions. Keep it optional.
        if expand_prompts and mode != "a2v":
            from kandinsky.core.components.beautifier import Qwen25Beautifier
            self.pipe.beautifier = Qwen25Beautifier()
        else:
            self.pipe.beautifier = NullBeautifier()

        # FPS and text length are native pipeline-level settings.
        self.pipe.fps = float(fps)
        self.pipe.audio_fps = 44100
        self.pipe.text_embedder.max_length = max_sequence_length

        class ProgressBridge:
            def __init__(self, total):
                self.total = max(1, int(total))
                self.current = 0
            def update(self, n=1):
                self.current = min(self.total, self.current + int(n))
                emit(
                    "progress", job_id=job_id, step=self.current,
                    total_steps=self.total,
                    progress=round(self.current * 90 / self.total, 1),
                    phase=f"تولید Kandinsky · گام {self.current} از {self.total}",
                )
            def close(self):
                return None

        original_progress = pipeline_module.denoising_progress
        pipeline_module.denoising_progress = lambda total, **kwargs: ProgressBridge(total)
        try:
            emit("progress", job_id=job_id, step=0, total_steps=steps, progress=2,
                 phase="آماده‌سازی ورودی‌ها و تنظیمات Pipeline بومی")
            kwargs = {
                "text": prompt,
                "height": height,
                "width": width,
                "latent_frames": latent_frames,
                "num_steps": steps,
                "guidance_weight": guidance,
                # PiFlow uses the per-job PiFlowConfig above; this legacy
                # argument remains at the pinned preset default for API parity.
                "scheduler_scale": 5.0,
                "seed": seed,
                "negative_text": negative if negative else "Static, 2D cartoon, cartoon, worst quality, low quality, ugly, deformed, walking backwards",
                "sample_audio": sample_audio,
                "save_path": str(output),
                "show_progress": True,
            }
            if image_input is not None:
                kwargs["image"] = image_input
                if mode == "i2av":
                    scheme = str(params.get("visual_cond_scheme", "pretrain"))
                    if scheme not in ("pretrain", "i2v", "tail_cond_first_frame"):
                        raise ValueError("روش شرطی‌سازی تصویر مرجع نامعتبر است")
                    kwargs["visual_cond_scheme"] = scheme
                # The native pipeline automatically selects tail conditioning
                # when both first and last references are supplied.
            if audio_path is not None:
                kwargs["audio"] = audio_path
            if video_path is not None:
                kwargs["video"] = video_path

            emit("progress", job_id=job_id, step=0, total_steps=steps, progress=4,
                 phase="در حال انتقال اجزای لازم مدل به GPU1")
            started = time.monotonic()
            result = self.pipe(**kwargs)
            self.torch.cuda.synchronize()
            elapsed = round(time.monotonic() - started, 2)
        finally:
            pipeline_module.denoising_progress = original_progress

        if not output.is_file() or output.stat().st_size < 20000:
            raise RuntimeError("Pipeline بومی فایل MP4 معتبر تولید نکرد")
        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=94,
             phase="اعتبارسنجی فریم‌ها و ترک‌های صوتی MP4")

        frame_count = 0
        video_width = video_height = audio_sample_rate = None
        has_audio = False
        with av.open(str(output)) as container:
            video_stream = next((stream for stream in container.streams if stream.type == "video"), None)
            audio_stream = next((stream for stream in container.streams if stream.type == "audio"), None)
            if video_stream is None:
                raise RuntimeError("خروجی MP4 فاقد ترک ویدئو است")
            has_audio = audio_stream is not None
            if sample_audio and not has_audio:
                raise RuntimeError("صدا برای این حالت فعال بود، اما ترک صوتی در MP4 وجود ندارد")
            if not sample_audio and has_audio:
                raise RuntimeError("برای حالت ویدئوی بدون صدا، ترک صوتی غیرمنتظره ایجاد شد")
            video_width, video_height = video_stream.width, video_stream.height
            if audio_stream is not None:
                audio_sample_rate = getattr(audio_stream, "rate", None) or getattr(audio_stream.codec_context, "sample_rate", None)
            for _frame in container.decode(video=0):
                frame_count += 1
        if frame_count <= 0:
            raise RuntimeError("MP4 فاقد فریم قابل خواندن است")
        if frame_count != actual_frames:
            raise RuntimeError(
                f"تعداد فریم خروجی با تنظیمات زمانی مدل سازگار نیست: "
                f"expected={actual_frames}, actual={frame_count}"
            )
        if not isinstance(audio_sample_rate, int) or audio_sample_rate != 44100:
            raise RuntimeError(
                f"نرخ نمونه‌برداری صدای خروجی نامعتبر است؛ انتظار 44100Hz بود، دریافت شد: {audio_sample_rate}"
            )

        allocated = round(self.torch.cuda.memory_allocated(0) / 1024**3, 3)
        reserved = round(self.torch.cuda.memory_reserved(0) / 1024**3, 3)
        emit("video_metadata", job_id=job_id, width=video_width,
             height=video_height, fps=fps, duration_seconds=round(frame_count / fps, 3),
             frames=frame_count, has_audio=has_audio,
             audio_sample_rate=audio_sample_rate,
             steps=steps, guidance=guidance, piflow_shift=piflow_shift,
             seed=seed, generation_mode=mode,
             piflow_eps=piflow_eps,
             final_step_size_scale=final_step_size_scale,
             num_policy_substeps=num_policy_substeps,
             vram_allocated_gib=allocated, vram_reserved_gib=reserved)
        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=99,
             phase="فایل ویدئو و تنظیمات تولید ذخیره شد")
        del result
        gc.collect()
        self.torch.cuda.empty_cache()
        return str(output)

    def unload(self):
        try:
            self.model = None
            self.processor = None
            self.pipe = None
            self.kandinsky_backend = None
            self.kandinsky_native = False
            gc.collect()
            if self.torch is not None and self.torch.cuda.is_available():
                try:
                    self.torch.cuda.synchronize()
                    self.torch.cuda.empty_cache()
                except Exception:
                    pass
        finally:
            try:
                from attestation import unloaded_attestation
                self.runtime_attestation = unloaded_attestation(os.getpid(), self.worker_instance_id, time.time())
                emit("runtime_attestation", attestation=self.runtime_attestation)
            finally:
                self._release_gpu1_lifetime_lock()
                emit("unloaded", message="مدل تخلیه شد و حافظه CUDA آزاد شد")


def main():
    if MODE not in ("image", "video"):
        emit("load_failed", error="نوع Worker نامعتبر است")
        return 2
    worker = ModelWorker()
    try:
        worker.load()
    except Exception as exc:
        emit("load_failed", error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-5000:]}")
        worker.unload()
        return 2
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        try:
            command = json.loads(line)
        except Exception:
            continue
        kind = command.get("type")
        if kind == "shutdown":
            worker.unload()
            return 0
        if kind != "generate":
            continue
        job_id = command.get("job_id", "unknown")
        heartbeat_stop = threading.Event()

        def heartbeat():
            while not heartbeat_stop.wait(2.0):
                emit(
                    "worker_heartbeat",
                    job_id=job_id,
                    heartbeat_at=datetime.now(timezone.utc).isoformat(),
                )

        heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
        heartbeat_thread.start()
        try:
            worker.generate(job_id, command.get("request") or {}, command.get("execution_target") or {})
        except KeyboardInterrupt:
            emit("job_cancelled", job_id=job_id)
            worker.unload()
            return 130
        except BaseException as exc:
            if isinstance(exc, (SystemExit, KeyboardInterrupt)):
                raise
            emit("job_failed", job_id=job_id, error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-8000:]}")
            try:
                if worker.torch is not None and worker.torch.cuda.is_available():
                    worker.torch.cuda.synchronize()
                    worker.torch.cuda.empty_cache()
            except Exception:
                pass
        finally:
            heartbeat_stop.set()
            heartbeat_thread.join(timeout=1)
    worker.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
