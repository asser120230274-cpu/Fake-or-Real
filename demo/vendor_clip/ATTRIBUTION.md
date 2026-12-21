# Upstream Attribution — OpenAI CLIP (`clip/model.py`)

This directory vendors **only** the model architecture definition file (`model.py`) and license (`LICENSE`) from the exact pinned OpenAI CLIP commit used in the Beyond ProGAN experiments:

- **Repository**: https://github.com/openai/CLIP
- **Pinned Commit**: `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`
- **Source Files**:
  - `model.py`: `https://raw.githubusercontent.com/openai/CLIP/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/clip/model.py` (`17,374` bytes, SHA-256 `9902cbe5ee90a1da2aa3e6f043e8a23dc1f8831193b963785c9af03d5c7bef2c`)
  - `LICENSE`: `https://raw.githubusercontent.com/openai/CLIP/d05afc436d78f1c48dc0dbf8e5980a9d471f35f6/LICENSE` (`1,064` bytes, SHA-256 `987e63b32f6c89ff5160e429458a872ff048e6860b590a3912e938f9da8f14db`)
- **License**: MIT License (Copyright (c) 2021 OpenAI) — see `LICENSE` in this directory.
- **Modifications**: **None.** Both files are unmodified upstream copies.
- **Usage Scope**: Only `build_model(state_dict)` is imported to reconstruct the ViT-L/14 image encoder from the locally saved official TorchScript checkpoint (`Original_Drive/final_backup_v1/pretrained/ViT-L-14.pt`). No tokenizer, text encoding, or network weight download is performed.
