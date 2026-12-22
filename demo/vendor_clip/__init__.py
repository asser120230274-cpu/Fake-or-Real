"""Vendored OpenAI CLIP image-encoder architecture (pinned commit d05afc43...).

Only clip/model.py is included (no tokenizer, text encoding, or download helpers).
See LICENSE and ATTRIBUTION.md in this directory for upstream MIT license terms.
"""

from .model import build_model

__all__ = ["build_model"]
