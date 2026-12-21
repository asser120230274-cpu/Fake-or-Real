"""
Frozen CLIP ViT-L/14 + Binary Linear Classifier wrapper.
Follows Ojha et al. (CVPR 2023), "Towards Universal Fake Image Detectors
That Generalize Across Generative Models".
"""

from pathlib import Path
import sys
import torch
import torch.nn as nn
import torchvision.transforms as T

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]


def get_eval_transform(crop_size: int = 224) -> T.Compose:
    """Exact preprocessing pipeline used in UniversalFakeDetect validate.py."""
    return T.Compose([
        T.CenterCrop(crop_size),
        T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def load_clip_detector(
    ckpt_path: str | Path,
    official_repo_path: str | Path = "/content/UniversalFakeDetect",
    arch: str = "CLIP:ViT-L/14",
    device: str | None = None,
) -> tuple[nn.Module, torch.device]:
    """
    Load the frozen CLIP visual backbone and attach a trained binary linear head
    (checkpoint must contain 'weight' of shape (1, 768) and 'bias' of shape (1,)).
    """
    repo_str = str(Path(official_repo_path).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from models import get_model

    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = get_model(arch)

    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if "weight" not in state or "bias" not in state:
        raise ValueError(f"Expected linear-head keys ['weight', 'bias'], got {list(state.keys())}")
    model.fc.load_state_dict(state)

    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, dev


@torch.no_grad()
def extract_features(model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Return frozen 768-D CLIP image embeddings (independent of model.fc)."""
    return model(batch, return_feature=True).float()
