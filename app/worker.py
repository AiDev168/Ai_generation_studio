#!/usr/bin/env python3
"""One persistent, isolated model process for GPU1. Protocol is JSON-lines on stdout."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

MODE = sys.argv[1] if len(sys.argv) > 1 else ""
BASE = Path("/srv/ai/generation")
HIDREAM_REPO = BASE / "runtime/HiDream-O1-Image"
HIDREAM_MODEL = BASE / "models/HiDream-O1-Image"
KANDINSKY_MODEL = BASE / "models/Kandinsky-6.0-Lite-distill-5s-Diffusers"

PROTOCOL = sys.stdout
sys.stdout = sys.stderr


def emit(event_type: str, **fields):
    payload = {"type": event_type, "time": time.time(), **fields}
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
        self.mode = MODE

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
        if not (HIDREAM_REPO / "inference.py").is_file() or not (HIDREAM_MODEL / "config.json").is_file():
            raise RuntimeError("فایل‌های HiDream در مسیر مصوب پیدا نشدند")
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
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        tokenizer.boi_token = "<|boi_token|>"
        tokenizer.bor_token = "<|bor_token|>"
        tokenizer.eor_token = "<|eor_token|>"
        tokenizer.bot_token = "<|bot_token|>"
        tokenizer.tms_token = "<|tms_token|>"
        self.hidream_pipeline = hidream_pipeline

    def load_kandinsky(self):
        if not (KANDINSKY_MODEL / "model_index.json").is_file():
            raise RuntimeError("فایل‌های Kandinsky در مسیر مصوب پیدا نشدند")
        from diffusers import Kandinsky6TI2VAPipeline
        self.pipe = Kandinsky6TI2VAPipeline.from_pretrained(
            str(KANDINSKY_MODEL), torch_dtype=self.torch.bfloat16,
            local_files_only=True,
        )
        self.pipe.transformer.set_attention_backend("native")
        self.pipe.enable_model_cpu_offload()

    def generate(self, job_id: str, request: dict):
        start = time.monotonic()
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
        from PIL import Image
        from diffusers.utils import encode_video
        params = request.get("params") or {}
        prompt = str(request.get("prompt", "")).strip()
        if not prompt:
            raise ValueError("پرامپت ویدئو خالی است")
        speech_text = str(params.get("speech_text", "")).strip()
        speech_enabled = bool(params.get("speech_enabled", False))
        sample_audio = bool(params.get("sample_audio", True))
        if speech_enabled and not speech_text:
            raise ValueError("برای تولید گفتار، متن گفتار را وارد کنید")
        if speech_text and not sample_audio:
            raise ValueError("برای تولید گفتار و Lip Sync باید تولید صدا فعال باشد")
        if speech_text:
            # Official Kandinsky token convention for explicitly spoken text.
            prompt += f"\nThe visible speaker clearly says <S>{speech_text}<E>."
        width = int(params.get("width", 864))
        height = int(params.get("height", 480))
        fps = float(params.get("frame_rate", 24))
        if width % 16 or height % 16 or width < 432 or height < 432 or width > 1280 or height > 1280:
            raise ValueError("ابعاد ویدئو باید مضرب ۱۶ و در محدوده 432 تا 1280 باشند")
        if fps not in (12.0, 15.0, 20.0, 24.0, 30.0):
            raise ValueError("FPS مجاز: 12، 15، 20، 24 یا 30")
        # Preserve approximately five seconds and satisfy 1 + k*4 temporal layout.
        num_frames = 1 + round((5.0 * fps) / 4.0) * 4
        steps = 10  # fixed by the approved distilled checkpoint
        guidance = 1.0  # required by the approved distilled Piflow checkpoint
        image = None
        paths = request.get("uploaded_paths") or []
        if len(paths) > 1:
            raise ValueError("برای Image-to-Video در این پنل یک تصویر مرجع استفاده می‌شود")
        if paths:
            image = Image.open(paths[0]).convert("RGB")
        seed = int(params.get("seed", -1))
        generator = None
        if seed >= 0:
            generator = self.torch.Generator(device="cuda").manual_seed(seed)
        output = Path(request["output_path"])
        output.parent.mkdir(parents=True, exist_ok=True)

        def callback_on_step_end(_pipe, step_index, _timestep, callback_kwargs):
            emit("progress", job_id=job_id, step=int(step_index) + 1, total_steps=steps,
                 progress=round((int(step_index) + 1) * 100 / steps, 1),
                 phase=f"تولید ویدئو و صدا · گام {int(step_index)+1} از {steps}")
            return callback_kwargs

        import inspect
        call_parameters = inspect.signature(self.pipe.__call__).parameters
        kwargs = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "sample_audio": sample_audio,
            "expand_prompts": bool(params.get("expand_prompts", False)),
        }
        if "frame_rate" in call_parameters:
            kwargs["frame_rate"] = fps
        elif fps != 24.0:
            raise ValueError("نسخه Diffusers نصب‌شده فقط FPS پیش‌فرض 24 را در این Pipeline ارائه می‌کند")
        if "max_sequence_length" in call_parameters:
            kwargs["max_sequence_length"] = int(params.get("max_sequence_length", 1024))
        if "callback_on_step_end" in call_parameters:
            kwargs["callback_on_step_end"] = callback_on_step_end
        else:
            raise RuntimeError("نسخه Diffusers نصب‌شده callback پیشرفت مرحله‌ای Kandinsky را ارائه نمی‌کند")
        if image is not None:
            kwargs["image"] = image
        if generator is not None:
            kwargs["generator"] = generator
        negative = str(params.get("negative_prompt", "")).strip()
        if negative:
            kwargs["negative_prompt"] = negative

        result = self.pipe(**kwargs)
        self.torch.cuda.synchronize()
        frames = result.frames[0]
        if len(frames) != num_frames:
            raise RuntimeError(f"تعداد فریم غیرمنتظره است: {len(frames)} به‌جای {num_frames}")
        audio = None
        sample_rate = None
        if sample_audio:
            if not getattr(result, "audio", None) or result.audio[0] is None:
                raise RuntimeError("مدل صدا را برنگرداند")
            audio = result.audio[0]
            sample_rate = int(self.pipe.audio_sample_rate)
            if sample_rate != 44100:
                raise RuntimeError(f"نرخ نمونه‌برداری صوت غیرمنتظره است: {sample_rate}")
        emit("progress", job_id=job_id, step=steps, total_steps=steps, progress=96, phase="در حال رمزگذاری MP4 و صوت")
        if audio is not None:
            encode_video(frames, fps=fps, output_path=str(output), audio=audio[None], audio_sample_rate=sample_rate)
        else:
            encode_video(frames, fps=fps, output_path=str(output))
        if not output.is_file() or output.stat().st_size < 20000:
            raise RuntimeError("فایل MP4 خروجی معتبر نیست")
        del result, frames, audio, image
        gc.collect()
        self.torch.cuda.empty_cache()
        return str(output)

    def unload(self):
        self.model = None
        self.processor = None
        self.pipe = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            try:
                self.torch.cuda.synchronize()
                self.torch.cuda.empty_cache()
            except Exception:
                pass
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
        try:
            worker.generate(job_id, command.get("request") or {})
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
    worker.unload()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
