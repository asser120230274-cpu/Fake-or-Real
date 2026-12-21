"""Offline PyTorch/CLIP inference engine for Beyond ProGAN (clean_42_39987 & B3).

Follows master notebook Cell 25 loading, preprocessing, and scoring parity:
- Reads model weights strictly from local Original_Drive/final_backup_v1/ (no downloads).
- Verifies ZIP and pretrained checkpoint SHA-256 checksums before loading.
- Applies RGB decode, bicubic short-side resize to 224, center crop 224, NumPy uint8 copy.
- Applies raw float32 768-D CLIP embeddings (NO L2 normalization) to clean_clip_42 linear head.
- Loads B3 as resnet50(weights=None) with 1-output Linear fc and strict=True state loading.
- Lazy-loads models, runs batch size 1 under torch.inference_mode(), and falls back to CPU
  if GPU VRAM is insufficient (designed for 4 GB RTX 3050 laptops).
- Never reads filenames, labels, or cached scores during inference.

Concurrency safety on Windows / Python 3.15:
- `SingleThreadInferenceWorker` executes ALL PyTorch, CUDA, NumPy, and Pillow operations
  on a single persistent daemon thread fed via `queue.Queue`, while exposing non-blocking
  cached status reads so HTTP handlers never stall or trigger multi-thread crashes.
"""

from __future__ import annotations

import gc
import io
import json
import queue
import threading
import time
import zipfile
from typing import Any

from .config import (
    B3_CHECKPOINT_MEMBER,
    CLIP_CHECKPOINT_MEMBER,
    MODEL_DISPLAY_NAMES,
    MODEL_SUBTITLES,
    MODEL_ZIP_SHA256,
    TARGET_MODELS,
    ProjectPaths,
    sha256_bytes,
    sha256_file,
)


class InferenceUnavailableError(RuntimeError):
    """Raised when required ML runtime packages or verified artifacts are unavailable."""


def check_runtime_dependencies() -> dict[str, Any]:
    """Probe required runtime libraries without installing or downloading anything."""
    info: dict[str, Any] = {
        "ready": False,
        "missing": [],
        "versions": {},
        "cuda_available": False,
        "gpu_name": None,
        "vram_mb": None,
    }
    for mod_name in ("torch", "torchvision", "PIL", "numpy"):
        try:
            mod = __import__(mod_name)
            info["versions"][mod_name] = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            info["missing"].append(f"{mod_name} ({type(exc).__name__}: {exc})")

    try:
        from .vendor_clip.model import build_model  # noqa: F401

        info["versions"]["clip_model_py"] = (
            "openai/CLIP@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 (image encoder only)"
        )
    except Exception as exc:
        info["missing"].append(f"demo.vendor_clip.model ({type(exc).__name__}: {exc})")

    if not info["missing"]:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_mb"] = round(props.total_memory / (1024 * 1024), 1)
        info["ready"] = True
    return info


def verify_artifacts(paths: ProjectPaths) -> dict[str, Any]:
    """Verify ZIP checksum, pretrained ViT-L-14 checksum, and target checkpoint hashes."""
    if not paths.inference_config.is_file():
        raise InferenceUnavailableError(f"Missing inference config: {paths.inference_config.name}")
    if not paths.model_zip.is_file():
        raise InferenceUnavailableError(f"Missing model archive: {paths.model_zip.name}")
    if not paths.pretrained_manifest.is_file():
        raise InferenceUnavailableError("Missing pretrained_manifest.json")
    if not paths.vit_l14_path.is_file():
        raise InferenceUnavailableError("Missing pretrained/ViT-L-14.pt")

    config = json.loads(paths.inference_config.read_text(encoding="utf-8"))
    actual_zip_sha = sha256_file(paths.model_zip)
    if actual_zip_sha != MODEL_ZIP_SHA256:
        raise InferenceUnavailableError(
            f"Model ZIP SHA-256 mismatch: expected {MODEL_ZIP_SHA256}, got {actual_zip_sha}"
        )

    pre_manifest = json.loads(paths.pretrained_manifest.read_text(encoding="utf-8"))
    vit_rec = pre_manifest.get("ViT-L-14.pt")
    if not vit_rec:
        raise InferenceUnavailableError("ViT-L-14.pt missing from pretrained_manifest.json")
    vit_size = paths.vit_l14_path.stat().st_size
    if vit_size != vit_rec["bytes"]:
        raise InferenceUnavailableError(
            f"ViT-L-14.pt size mismatch: expected {vit_rec['bytes']}, got {vit_size}"
        )
    vit_sha = sha256_file(paths.vit_l14_path)
    if vit_sha != vit_rec["sha256"]:
        raise InferenceUnavailableError(
            f"ViT-L-14.pt SHA-256 mismatch: expected {vit_rec['sha256']}, got {vit_sha}"
        )

    expected_members = {
        "clean_42_39987": CLIP_CHECKPOINT_MEMBER,
        "B3": B3_CHECKPOINT_MEMBER,
    }
    checkpoint_hashes: dict[str, str] = {}
    with zipfile.ZipFile(paths.model_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise InferenceUnavailableError(f"Corrupt ZIP entry: {bad}")
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        frozen = json.loads(zf.read("config/frozen_models.json").decode("utf-8"))
        thresholds = json.loads(zf.read("config/thresholds.json").decode("utf-8"))["thresholds"]
        if thresholds != config["thresholds"]:
            raise InferenceUnavailableError("thresholds.json does not match inference_config.json")
        if frozen["split_sha256"] != config["split_sha256"]:
            raise InferenceUnavailableError("split_sha256 mismatch between frozen_models.json and config")
        for model_name, member in expected_members.items():
            raw = zf.read(member)
            digest = sha256_bytes(raw)
            if digest != manifest[member]["sha256"]:
                raise InferenceUnavailableError(f"manifest SHA-256 mismatch for {member}")
            if digest != frozen["checkpoint_sha256"][model_name]:
                raise InferenceUnavailableError(f"frozen_models SHA-256 mismatch for {model_name}")
            checkpoint_hashes[model_name] = digest

    return {
        "model_zip_sha256": actual_zip_sha,
        "vit_l14_sha256": vit_sha,
        "vit_l14_bytes": vit_size,
        "checkpoint_sha256": checkpoint_hashes,
        "split_sha256": config["split_sha256"],
        "config": config,
    }


def _classify_default(logit: float) -> str:
    return "AI-Generated" if logit >= 0.0 else "Real"


class OfflineDetectorEngine:
    """Lazy-loading, offline, VRAM-aware inference engine for clean_42_39987 and B3."""

    def __init__(self, paths: ProjectPaths, prefer_device: str = "auto") -> None:
        self.paths = paths
        self.prefer_device = prefer_device
        self._lock = threading.Lock()
        self._verified: dict[str, Any] | None = None
        self._config: dict[str, Any] | None = None
        self._states: dict[str, Any] | None = None
        self._clip_model: Any = None
        self._b3_model: Any = None
        self._active_device: str | None = None
        self._fallback_reason: str | None = None
        self._geometry: Any = None

    def _ensure_imports_and_verify(self) -> None:
        deps = check_runtime_dependencies()
        if not deps["ready"]:
            raise InferenceUnavailableError(
                "Missing required runtime packages: " + "; ".join(deps["missing"])
            )
        if self._verified is None:
            self._verified = verify_artifacts(self.paths)
            self._config = self._verified["config"]

    def _choose_device(self) -> str:
        import torch

        if self.prefer_device == "cpu":
            return "cpu"
        if self.prefer_device == "cuda":
            if not torch.cuda.is_available():
                self._fallback_reason = "CUDA requested but unavailable; fell back to CPU."
                return "cpu"
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_states_from_zip(self) -> dict[str, Any]:
        import torch

        if self._states is not None:
            return self._states
        states: dict[str, Any] = {}
        with zipfile.ZipFile(self.paths.model_zip, "r") as zf:
            for model_name, member in (
                ("clean_42_39987", CLIP_CHECKPOINT_MEMBER),
                ("B3", B3_CHECKPOINT_MEMBER),
            ):
                raw = zf.read(member)
                states[model_name] = torch.load(
                    io.BytesIO(raw),
                    map_location="cpu",
                    weights_only=True,
                )
        self._states = states
        return states

    def _get_geometry(self) -> Any:
        if self._geometry is None:
            from torchvision import transforms as T

            cfg = self._config
            assert cfg is not None
            interp = T.InterpolationMode.BICUBIC
            self._geometry = T.Compose(
                [
                    T.Resize(int(cfg["resize_short_side"]), interpolation=interp),
                    T.CenterCrop(int(cfg["center_crop"])),
                ]
            )
        return self._geometry

    def _preprocess_bytes(self, raw_bytes: bytes, device: str) -> tuple[Any, Any, tuple[int, int], str]:
        import numpy as np
        import torch
        from PIL import Image

        cfg = self._config
        assert cfg is not None
        with Image.open(io.BytesIO(raw_bytes)) as src:
            img_format = (src.format or "UNKNOWN").upper()
            size = src.size
            rgb = src.convert("RGB")
        # Copy via NumPy instead of T.PILToTensor() to avoid a Windows/Python 3.15
        # buffer access violation in torchvision.transforms.functional.pil_to_tensor.
        cropped = self._get_geometry()(rgb)
        arr = np.array(cropped, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous().unsqueeze(0).to(device)
        x = tensor.float() / 255.0

        clip_mean = x.new_tensor(cfg["clip_mean"])[None, :, None, None]
        clip_std = x.new_tensor(cfg["clip_std"])[None, :, None, None]
        x_clip = (x - clip_mean) / clip_std

        res_mean = x.new_tensor(cfg["resnet_mean"])[None, :, None, None]
        res_std = x.new_tensor(cfg["resnet_std"])[None, :, None, None]
        x_resnet = (x - res_mean) / res_std
        return x_clip, x_resnet, size, img_format

    def _evict_models(self) -> None:
        import torch

        self._clip_model = None
        self._b3_model = None
        self._active_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_clip_loaded(self, device: str, force_evict: bool = False) -> Any:
        import torch

        from .vendor_clip.model import build_model

        if self._clip_model is not None and self._active_device == device:
            return self._clip_model
        # If transitioning devices or explicitly reclaiming VRAM, evict B3 first.
        if (force_evict or (self._active_device is not None and self._active_device != device)) and self._b3_model is not None:
            self._b3_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        torch.set_float32_matmul_precision("highest")
        # Exact OpenAI CLIP jit=False loading logic using local TorchScript checkpoint.
        with open(self.paths.vit_l14_path, "rb") as opened_file:
            jit_model = torch.jit.load(opened_file, map_location="cpu").eval()
            state_dict = jit_model.state_dict()
        del jit_model
        model = build_model(state_dict).to(device)
        if str(device) == "cpu":
            model.float()
        model.eval()
        model.requires_grad_(False)
        self._clip_model = model
        self._active_device = device
        return model

    def _ensure_b3_loaded(self, device: str, force_evict: bool = False) -> Any:
        import torch
        from torchvision.models import resnet50

        if self._b3_model is not None and self._active_device == device:
            return self._b3_model
        # If transitioning devices or explicitly reclaiming VRAM, evict ViT-L/14 first.
        if (force_evict or (self._active_device is not None and self._active_device != device)) and self._clip_model is not None:
            self._clip_model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        states = self._load_states_from_zip()
        model = resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
        model.load_state_dict(states["B3"], strict=True)
        model = model.to(device).eval().requires_grad_(False)
        self._b3_model = model
        self._active_device = device
        return model

    def _run_on_device(self, raw_bytes: bytes, device: str, sequential_evict: bool = False) -> dict[str, Any]:
        import torch
        from torch.nn import functional as F

        states = self._load_states_from_zip()
        x_clip, x_resnet, img_size, img_format = self._preprocess_bytes(raw_bytes, device)

        results: dict[str, dict[str, Any]] = {}
        with torch.inference_mode():
            # 1. Clean CLIP linear probe (raw projected 768-D float32 features, NO L2 norm)
            t0 = time.perf_counter()
            clip_model = self._ensure_clip_loaded(device, force_evict=sequential_evict)
            features = clip_model.encode_image(x_clip).float()
            head = states["clean_42_39987"]
            logit_clip = float(
                F.linear(
                    features,
                    head["weight"].to(device),
                    head["bias"].to(device),
                )
                .flatten()
                .item()
            )
            dt_clip_ms = (time.perf_counter() - t0) * 1000.0
            results["clean_42_39987"] = {
                "model_id": "clean_42_39987",
                "display_name": MODEL_DISPLAY_NAMES["clean_42_39987"],
                "subtitle": MODEL_SUBTITLES["clean_42_39987"],
                "prediction": _classify_default(logit_clip),
                "raw_logit": logit_clip,
                "decision_rule": "AI-Generated when score >= 0.0 (frozen default threshold)",
                "threshold": 0.0,
                "comparison": ">=",
                "device": device,
                "latency_ms": round(dt_clip_ms, 2),
            }

            # 2. Fine-tuned ResNet-50 (B3)
            t1 = time.perf_counter()
            b3_model = self._ensure_b3_loaded(device, force_evict=sequential_evict)
            logit_b3 = float(b3_model(x_resnet).flatten().float().item())
            dt_b3_ms = (time.perf_counter() - t1) * 1000.0
            results["B3"] = {
                "model_id": "B3",
                "display_name": MODEL_DISPLAY_NAMES["B3"],
                "subtitle": MODEL_SUBTITLES["B3"],
                "prediction": _classify_default(logit_b3),
                "raw_logit": logit_b3,
                "decision_rule": "AI-Generated when score >= 0.0 (frozen default threshold)",
                "threshold": 0.0,
                "comparison": ">=",
                "device": device,
                "latency_ms": round(dt_b3_ms, 2),
            }

        split_sha = self._verified["split_sha256"] if self._verified else None
        return {
            "mode": "LIVE_INFERENCE",
            "device": device,
            "fallback_reason": self._fallback_reason,
            "image_width": img_size[0],
            "image_height": img_size[1],
            "image_format": img_format,
            "models": [results[m] for m in TARGET_MODELS],
            "total_latency_ms": round(dt_clip_ms + dt_b3_ms, 2),
            "checksums_verified": self._verified is not None,
            "split_sha256_prefix": split_sha[:16] if split_sha else None,
            "note": "Raw decision scores are uncalibrated signed margins, not probabilities.",
        }

    def predict_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        """Run both clean_42_39987 and B3 on raw image bytes (batch size 1)."""
        with self._lock:
            self._ensure_imports_and_verify()
            device = self._choose_device()
            try:
                return self._run_on_device(raw_bytes, device, sequential_evict=False)
            except Exception as exc:
                msg = str(exc).lower()
                is_oom = (
                    device == "cuda"
                    and (
                        "out of memory" in msg
                        or "cuda error" in msg
                        or type(exc).__name__ == "OutOfMemoryError"
                    )
                )
                if not is_oom:
                    raise
                # First retry sequentially on CUDA after reclaiming VRAM
                self._evict_models()
                try:
                    self._fallback_reason = (
                        f"GPU memory limit encountered ({type(exc).__name__}); "
                        "switched to sequential GPU model loading."
                    )
                    return self._run_on_device(raw_bytes, "cuda", sequential_evict=True)
                except Exception as exc2:
                    self._fallback_reason = (
                        f"GPU memory limit persisted ({type(exc2).__name__}); "
                        "automatically fell back to CPU."
                    )
                    self._evict_models()
                    return self._run_on_device(raw_bytes, "cpu", sequential_evict=False)

    def artifacts_present(self) -> dict[str, bool]:
        return {
            "model_zip": self.paths.model_zip.is_file(),
            "vit_l14": self.paths.vit_l14_path.is_file(),
            "inference_config": self.paths.inference_config.is_file(),
            "demo_manifest": self.paths.demo_manifest.is_file(),
            "demo_samples_dir": self.paths.demo_samples_dir.is_dir(),
        }

    def status(self) -> dict[str, Any]:
        deps = check_runtime_dependencies()
        return {
            "runtime_ready": deps["ready"],
            "missing_packages": deps["missing"],
            "versions": deps["versions"],
            "cuda_available": deps["cuda_available"],
            "gpu_name": deps["gpu_name"],
            "vram_mb": deps["vram_mb"],
            "artifacts_present": self.artifacts_present(),
            "checksums_verified": self._verified is not None,
            "active_device": self._active_device,
            "fallback_reason": self._fallback_reason,
        }


class SingleThreadInferenceWorker:
    """Runs all ML runtime checks and inference on one persistent daemon thread.

    Prevents both:
    1. Browser HTTP connection blocking (health/static/thumbnail routes never wait on torch).
    2. Windows / Python 3.15 multi-thread PyTorch/CUDA/Pillow access violations (0xC0000005).
    """

    def __init__(self, paths: ProjectPaths, prefer_device: str = "auto") -> None:
        self.paths = paths
        self.engine = OfflineDetectorEngine(paths=paths, prefer_device=prefer_device)
        self._jobs: queue.Queue[tuple[str, Any, threading.Event, dict[str, Any]]] = queue.Queue()
        self._status_lock = threading.Lock()
        self._status: dict[str, Any] = {
            "state": "initializing",
            "offline": True,
            "runtime_ready": False,
            "missing_packages": [],
            "versions": {},
            "cuda_available": False,
            "gpu_name": None,
            "vram_mb": None,
            "artifacts_present": self.engine.artifacts_present(),
            "checksums_verified": False,
            "split_sha256_prefix": None,
            "active_device": None,
            "prefer_device": prefer_device,
            "fallback_reason": None,
            "error": None,
            "message": "Initializing local runtime and verifying model checksums…",
        }
        self._thread = threading.Thread(
            target=self._run_loop,
            name="cse429-gpu-worker",
            daemon=True,
        )
        self._thread.start()
        # Trigger background probe immediately so HTTP server starts serving in < 10 ms.
        self._jobs.put(("probe", None, threading.Event(), {}))

    def _update_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            self._status.update(kwargs)

    def _do_probe(self) -> None:
        deps = check_runtime_dependencies()
        artifacts = self.engine.artifacts_present()
        if not deps["ready"]:
            self._update_status(
                state="fallback",
                runtime_ready=False,
                missing_packages=deps["missing"],
                versions=deps["versions"],
                cuda_available=False,
                gpu_name=None,
                vram_mb=None,
                artifacts_present=artifacts,
                checksums_verified=False,
                error="Missing required runtime packages: " + "; ".join(deps["missing"]),
                message="Runtime prerequisites missing; saved-example fallback active.",
            )
            return

        self._update_status(
            runtime_ready=True,
            missing_packages=[],
            versions=deps["versions"],
            cuda_available=deps["cuda_available"],
            gpu_name=deps["gpu_name"],
            vram_mb=deps["vram_mb"],
            artifacts_present=artifacts,
            message="Verifying local model archive and checkpoint SHA-256 checksums…",
        )
        try:
            verified = verify_artifacts(self.paths)
            self.engine._verified = verified
            self.engine._config = verified["config"]
            split_sha = verified.get("split_sha256") or ""
            self._update_status(
                state="ready",
                checksums_verified=True,
                split_sha256_prefix=split_sha[:16] if split_sha else None,
                error=None,
                message="Ready for local offline inference (models load lazily on first run).",
            )
        except Exception as exc:
            self._update_status(
                state="fallback",
                checksums_verified=False,
                error=str(exc),
                message="Artifact verification failed; saved-example fallback active.",
            )

    def _run_loop(self) -> None:
        while True:
            kind, payload, done, box = self._jobs.get()
            try:
                if kind == "stop":
                    box["ok"] = True
                    return
                if kind == "probe":
                    self._do_probe()
                    box["ok"] = True
                elif kind == "predict":
                    result = self.engine.predict_bytes(payload)
                    self._update_status(
                        active_device=self.engine._active_device,
                        checksums_verified=self.engine._verified is not None,
                        fallback_reason=self.engine._fallback_reason,
                        state="ready",
                    )
                    box["result"] = result
                else:
                    box["error"] = RuntimeError(f"Unknown worker job: {kind}")
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

    def get_cached_status(self) -> dict[str, Any]:
        """Return latest cached runtime status immediately without blocking on torch."""
        with self._status_lock:
            snap = dict(self._status)
            snap["artifacts_present"] = dict(self._status["artifacts_present"])
            snap["versions"] = dict(self._status["versions"])
            snap["missing_packages"] = list(self._status["missing_packages"])
            return snap

    def predict_bytes(self, raw_bytes: bytes, timeout: float = 180.0) -> dict[str, Any]:
        """Submit raw image bytes to the single persistent worker thread and wait for output."""
        done = threading.Event()
        box: dict[str, Any] = {}
        self._jobs.put(("predict", raw_bytes, done, box))
        if not done.wait(timeout=timeout):
            raise TimeoutError(f"Inference timed out after {timeout:.0f}s")
        if "error" in box:
            raise box["error"]
        return box["result"]

    def shutdown(self, timeout: float = 2.0) -> None:
        if not self._thread.is_alive():
            return
        done = threading.Event()
        box: dict[str, Any] = {}
        self._jobs.put(("stop", None, done, box))
        done.wait(timeout=timeout)
        self._thread.join(timeout=timeout)
