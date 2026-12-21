"""Localhost-only web demo for Beyond ProGAN (zero external UI dependencies).

Serves a self-contained dark navy HTML/CSS/JS interface bound strictly to 127.0.0.1.
Architecture:
- `SafeThreadingHTTPServer` handles concurrent browser requests (HTML, health, thumbnails,
  speculative preconnect sockets) without stalling, closing each socket cleanly.
- `SingleThreadInferenceWorker` executes ALL PyTorch/CUDA/NumPy/Pillow work on ONE
  persistent daemon thread so GPU/Windows/Python 3.15 inference stays crash-free.
- Inference is strictly pixel-only: filenames, labels, and cached scores are never passed
  to the models. Post-hoc ground truth is attached only after inference finishes and only
  for built-in demo examples.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from .config import CURATED_DEMO_CASES, format_domain_label, get_paths
from .fallback_data import load_saved_fallback_examples
from .inference import InferenceUnavailableError, SingleThreadInferenceWorker

ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#0d1729"/>'
    '<rect x="3" y="3" width="26" height="26" rx="6" fill="none" stroke="#38bdf8" stroke-width="2"/>'
    '<circle cx="16" cy="16" r="5" fill="#38bdf8"/>'
    '<line x1="16" y1="6" x2="16" y2="26" stroke="#4ade80" stroke-width="1.5" stroke-opacity="0.7"/>'
    '</svg>'
)

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Beyond ProGAN — AI-Generated Image Detection</title>
<style>
  :root {
    --bg: #060c18;
    --bg-elev: #0a1324;
    --surface: #0d1729;
    --surface-2: #111f38;
    --surface-3: #152544;
    --border: #1e3154;
    --border-strong: #2f4b7a;
    --text: #eef3fb;
    --text-dim: #b4c2d9;
    --muted: #7f93b2;
    --accent: #38bdf8;
    --accent-hover: #0ea5e9;
    --accent-soft: rgba(56, 189, 248, 0.14);
    --real: #22c55e;
    --real-bright: #4ade80;
    --real-soft: rgba(34, 197, 94, 0.14);
    --real-border: rgba(74, 222, 128, 0.42);
    --fake: #ef4444;
    --fake-bright: #f87171;
    --fake-soft: rgba(239, 68, 68, 0.14);
    --fake-border: rgba(248, 113, 113, 0.45);
    --warn: #f59e0b;
    --warn-bright: #fbbf24;
    --warn-soft: rgba(245, 158, 11, 0.13);
    --warn-border: rgba(245, 158, 11, 0.42);
    --mono: "Cascadia Code", "Consolas", ui-monospace, SFMono-Regular, Menlo, monospace;
    --sans: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    --radius: 14px;
    --radius-sm: 10px;
    --shadow: 0 12px 32px rgba(2, 6, 16, 0.48);
  }

  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; min-height: 100%; }
  body {
    font-family: var(--sans);
    color: var(--text);
    background:
      radial-gradient(900px 460px at 8% -10%, rgba(14, 165, 233, 0.12), transparent 60%),
      radial-gradient(760px 420px at 95% -5%, rgba(34, 197, 94, 0.06), transparent 58%),
      var(--bg);
    line-height: 1.42;
    -webkit-font-smoothing: antialiased;
  }

  .app {
    max-width: 1480px;
    margin: 0 auto;
    padding: 12px 22px 24px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }

  /* Header */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 12px 18px;
    background: linear-gradient(180deg, rgba(17, 31, 56, 0.92), rgba(13, 23, 41, 0.92));
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 13px;
    min-width: 0;
  }
  .brand-mark {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: linear-gradient(145deg, #0ea5e9 0%, #1d4ed8 100%);
    display: grid;
    place-items: center;
    flex-shrink: 0;
    box-shadow: 0 4px 16px rgba(14, 165, 233, 0.35);
  }
  .brand h1 {
    margin: 0;
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.15;
    white-space: nowrap;
  }
  .brand .subtitle {
    margin: 2px 0 0;
    font-size: 0.84rem;
    color: var(--text-dim);
    white-space: nowrap;
  }

  .status-cluster {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 0.77rem;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--surface-2);
    color: var(--text-dim);
    white-space: nowrap;
  }
  .pill-ready {
    background: var(--real-soft);
    border-color: var(--real-border);
    color: var(--real-bright);
  }
  .pill-init {
    background: var(--accent-soft);
    border-color: rgba(56, 189, 248, 0.42);
    color: #7dd3fc;
  }
  .pill-warn {
    background: var(--warn-soft);
    border-color: var(--warn-border);
    color: var(--warn-bright);
  }
  .pill-offline {
    background: rgba(15, 29, 54, 0.9);
    border-color: var(--border-strong);
    color: #cbd8ec;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    flex-shrink: 0;
  }
  .dot-pulse {
    animation: pulse 1.4s ease-in-out infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.82); }
  }

  /* Main grid */
  .workspace {
    display: grid;
    grid-template-columns: minmax(360px, 440px) minmax(0, 1fr);
    gap: 18px;
    align-items: stretch;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 18px;
    box-shadow: var(--shadow);
    display: flex;
    flex-direction: column;
    gap: 13px;
    min-width: 0;
  }
  .panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .panel-title {
    margin: 0;
    font-size: 0.96rem;
    font-weight: 650;
    letter-spacing: 0.01em;
    color: var(--text);
  }
  .panel-caption {
    font-size: 0.78rem;
    color: var(--muted);
  }

  /* Dropzone (CRITICAL: display: block to prevent inline label overlap) */
  .dropzone {
    display: block;
    width: 100%;
    border: 1.5px dashed var(--border-strong);
    border-radius: var(--radius-sm);
    background: var(--bg-elev);
    padding: 14px 16px;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.16s ease, background 0.16s ease, transform 0.12s ease;
  }
  .dropzone:hover, .dropzone.dragover {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.08);
  }
  .dropzone input[type="file"] {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
  }
  .drop-inner {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 12px;
    pointer-events: none;
  }
  .drop-icon {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    background: var(--accent-soft);
    color: var(--accent);
    display: grid;
    place-items: center;
    flex-shrink: 0;
  }
  .drop-text {
    text-align: left;
    min-width: 0;
  }
  .drop-primary {
    display: block;
    font-size: 0.87rem;
    font-weight: 600;
    color: var(--text);
  }
  .drop-secondary {
    display: block;
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 1px;
  }

  /* Preview stage */
  .preview-stage {
    position: relative;
    width: 100%;
    height: 224px;
    background: #040914;
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .preview-stage img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: none;
  }
  .preview-empty {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 8px;
    color: var(--muted);
    font-size: 0.83rem;
    text-align: center;
    padding: 16px;
  }
  .preview-meta {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 0.78rem;
    color: var(--text-dim);
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 10px;
    min-height: 34px;
  }
  .preview-meta-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
    font-weight: 500;
  }
  .preview-meta-tag {
    color: var(--muted);
    font-size: 0.74rem;
    white-space: nowrap;
    flex-shrink: 0;
  }

  /* Buttons */
  .actions {
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 10px;
    margin-top: auto;
  }
  button {
    font-family: var(--sans);
    border: 1px solid var(--border-strong);
    border-radius: var(--radius-sm);
    font-size: 0.89rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.14s ease, border-color 0.14s ease, opacity 0.14s ease;
  }
  button:focus-visible, .thumb-card:focus-visible, .dropzone:focus-within {
    outline: 2px solid var(--accent);
    outline-offset: 2px;
  }
  .btn-primary {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 9px;
    padding: 11px 16px;
    background: linear-gradient(180deg, #0ea5e9, #0284c7);
    border-color: #38bdf8;
    color: #fff;
    box-shadow: 0 4px 16px rgba(14, 165, 233, 0.25);
  }
  .btn-primary:hover:not(:disabled) {
    background: linear-gradient(180deg, #38bdf8, #0ea5e9);
  }
  .btn-primary:disabled {
    opacity: 0.45;
    cursor: not-allowed;
    box-shadow: none;
  }
  .btn-primary.loading:disabled {
    opacity: 0.82;
    cursor: wait;
  }
  .btn-secondary {
    padding: 11px 16px;
    background: var(--surface-2);
    color: var(--text-dim);
    border-color: var(--border-strong);
  }
  .btn-secondary:hover:not(:disabled) {
    background: var(--surface-3);
    color: var(--text);
  }
  .btn-secondary:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }
  .spinner {
    width: 15px;
    height: 15px;
    border: 2px solid rgba(255, 255, 255, 0.35);
    border-top-color: #fff;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    display: none;
  }
  .btn-primary.loading .spinner { display: inline-block; }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* Inline error strip */
  .inline-alert {
    display: none;
    padding: 9px 12px;
    border-radius: 9px;
    font-size: 0.81rem;
    background: var(--fake-soft);
    border: 1px solid var(--fake-border);
    color: #fecaca;
  }
  .inline-alert.warn {
    background: var(--warn-soft);
    border-color: var(--warn-border);
    color: #fde68a;
  }

  /* Comparison Cards */
  .agreement-pill {
    display: none;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 650;
  }
  .agreement-pill.agree {
    display: inline-flex;
    background: var(--accent-soft);
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #7dd3fc;
  }
  .agreement-pill.disagree {
    display: inline-flex;
    background: var(--warn-soft);
    border: 1px solid var(--warn-border);
    color: var(--warn-bright);
  }

  .cards-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 15px;
    align-items: stretch;
  }
  .model-card {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    min-width: 0;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
  }
  .model-card.is-real {
    border-color: var(--real-border);
    box-shadow: inset 0 1px 0 rgba(74, 222, 128, 0.16);
  }
  .model-card.is-fake {
    border-color: var(--fake-border);
    box-shadow: inset 0 1px 0 rgba(248, 113, 113, 0.18);
  }
  .model-header {
    display: flex;
    flex-direction: column;
    gap: 2px;
  }
  .model-name {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -0.01em;
  }
  .model-sub {
    font-size: 0.78rem;
    color: var(--muted);
  }

  .verdict-box {
    border-radius: 10px;
    padding: 14px 12px;
    text-align: center;
    background: var(--bg-elev);
    border: 1px solid var(--border);
    min-height: 64px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .verdict-box.real {
    background: var(--real-soft);
    border-color: var(--real-border);
  }
  .verdict-box.fake {
    background: var(--fake-soft);
    border-color: var(--fake-border);
  }
  .verdict-text {
    font-size: 1.55rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    line-height: 1.1;
    color: var(--muted);
  }
  .verdict-box.real .verdict-text { color: var(--real-bright); }
  .verdict-box.fake .verdict-text { color: var(--fake-bright); }
  .verdict-text.idle {
    font-size: 0.92rem;
    font-weight: 500;
    letter-spacing: 0;
  }

  /* Zero-centered signed margin bar */
  .margin-wrap {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }
  .margin-labels {
    position: relative;
    display: flex;
    justify-content: space-between;
    font-size: 0.68rem;
    font-weight: 650;
    letter-spacing: 0.05em;
    color: var(--muted);
    text-transform: uppercase;
  }
  .margin-labels .lbl-zero {
    position: absolute;
    left: 50%;
    transform: translateX(-50%);
    color: var(--text-dim);
    font-family: var(--mono);
  }
  .margin-track {
    position: relative;
    height: 14px;
    border-radius: 999px;
    background: #060e1d;
    border: 1px solid var(--border);
    overflow: hidden;
  }
  .margin-fill {
    position: absolute;
    top: 0;
    bottom: 0;
    width: 0;
    left: 50%;
    transition: width 0.35s cubic-bezier(0.22, 1, 0.36, 1), left 0.35s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.2s ease;
  }
  .margin-fill.real {
    background: linear-gradient(90deg, #16a34a, #4ade80);
  }
  .margin-fill.fake {
    background: linear-gradient(90deg, #f87171, #dc2626);
  }
  .margin-center {
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    transform: translateX(-1px);
    background: #cbd8ec;
    opacity: 0.85;
  }

  .metrics {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: auto;
  }
  .metric-cell {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 10px;
    min-width: 0;
  }
  .metric-label {
    font-size: 0.69rem;
    color: var(--muted);
    margin-bottom: 2px;
    white-space: nowrap;
  }
  .metric-val {
    font-family: var(--mono);
    font-size: 0.96rem;
    font-weight: 700;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Post-hoc Ground Truth panel (built-in examples only) */
  .gt-panel {
    display: none;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    padding: 10px 14px;
    border-radius: var(--radius-sm);
    background: rgba(15, 29, 54, 0.85);
    border: 1px solid var(--border-strong);
    font-size: 0.83rem;
  }
  .gt-panel.visible { display: flex; }
  .gt-left {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
  }
  .gt-badge {
    padding: 2px 9px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.74rem;
    letter-spacing: 0.04em;
  }
  .gt-badge.real { background: var(--real-soft); color: var(--real-bright); border: 1px solid var(--real-border); }
  .gt-badge.fake { background: var(--fake-soft); color: var(--fake-bright); border: 1px solid var(--fake-border); }
  .gt-outcomes {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 0.79rem;
  }
  .gt-chip {
    padding: 3px 8px;
    border-radius: 6px;
    background: var(--bg-elev);
    border: 1px solid var(--border);
    color: var(--text-dim);
  }
  .gt-chip strong.ok { color: var(--real-bright); }
  .gt-chip strong.miss { color: var(--fake-bright); }

  /* Note */
  .score-note {
    font-size: 0.78rem;
    color: var(--muted);
    background: rgba(56, 189, 248, 0.06);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 9px;
    padding: 9px 12px;
    line-height: 1.45;
  }
  .score-note strong { color: #bae6fd; }

  /* Collapsible technical details */
  details.tech-details {
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: var(--radius-sm);
    padding: 0;
    overflow: hidden;
  }
  details.tech-details summary {
    padding: 9px 13px;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-dim);
    cursor: pointer;
    list-style: none;
    display: flex;
    align-items: center;
    justify-content: space-between;
    user-select: none;
  }
  details.tech-details summary::-webkit-details-marker { display: none; }
  details.tech-details summary::after {
    content: "▸";
    color: var(--muted);
    transition: transform 0.16s ease;
  }
  details.tech-details[open] summary::after { transform: rotate(90deg); }
  details.tech-details summary:hover { color: var(--text); }
  .tech-body {
    padding: 10px 13px 12px;
    border-top: 1px solid var(--border);
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px 18px;
    font-size: 0.77rem;
  }
  .tech-row {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 2px 0;
    border-bottom: 1px solid rgba(30, 49, 84, 0.55);
  }
  .tech-row span:first-child { color: var(--muted); white-space: nowrap; }
  .tech-row code {
    font-family: var(--mono);
    color: var(--text-dim);
    text-align: right;
    word-break: break-all;
  }

  /* Examples gallery */
  .examples-panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 15px 18px 17px;
    box-shadow: var(--shadow);
  }
  .examples-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }
  .examples-title-group {
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 10px;
  }
  .btn-toggle {
    padding: 6px 12px;
    font-size: 0.79rem;
    font-weight: 600;
    background: var(--surface-2);
    color: var(--text-dim);
    border: 1px solid var(--border-strong);
    border-radius: 8px;
    white-space: nowrap;
  }
  .btn-toggle:hover {
    border-color: var(--accent);
    color: var(--text);
  }
  .thumb-grid {
    display: grid;
    grid-template-columns: repeat(6, minmax(0, 1fr));
    gap: 11px;
  }
  .all-grid-wrap {
    display: none;
    margin-top: 14px;
    padding-top: 14px;
    border-top: 1px solid var(--border);
  }
  .all-grid-wrap.open { display: block; }
  .all-grid-label {
    font-size: 0.78rem;
    color: var(--muted);
    margin: 0 0 10px;
  }
  .thumb-card {
    appearance: none;
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0;
    overflow: hidden;
    text-align: left;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    transition: border-color 0.15s ease, transform 0.12s ease, box-shadow 0.15s ease;
  }
  .thumb-card:hover {
    border-color: var(--border-strong);
    transform: translateY(-1px);
  }
  .thumb-card.active {
    border-color: var(--accent);
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.25);
  }
  .thumb-img-wrap {
    width: 100%;
    height: 82px;
    background: #040914;
    overflow: hidden;
  }
  .thumb-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .thumb-meta {
    padding: 6px 8px;
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 0;
  }
  .thumb-domain {
    font-size: 0.76rem;
    font-weight: 650;
    color: var(--text);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .thumb-sub {
    font-size: 0.69rem;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Fallback table */
  .fallback-panel {
    display: none;
    background: rgba(245, 158, 11, 0.06);
    border: 1px solid var(--warn-border);
    border-radius: var(--radius);
    padding: 16px 18px;
  }
  .fallback-panel.visible { display: block; }
  .fallback-panel h3 {
    margin: 0 0 4px;
    font-size: 0.96rem;
    color: var(--warn-bright);
  }
  .fallback-panel p {
    margin: 0 0 10px;
    font-size: 0.8rem;
    color: #fde68a;
  }
  table.fb-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.8rem;
  }
  table.fb-table th, table.fb-table td {
    text-align: left;
    padding: 7px 10px;
    border-bottom: 1px solid rgba(245, 158, 11, 0.2);
  }
  table.fb-table th {
    color: #fcd34d;
    font-weight: 650;
  }
  table.fb-table code {
    font-family: var(--mono);
    font-size: 0.76rem;
    color: var(--text-dim);
  }

  /* Responsive breakpoints for 1920x1080, 1366x768, and narrow windows */
  @media (min-width: 1680px) {
    .app { padding: 24px 32px 40px; gap: 20px; }
    .preview-stage { height: 320px; }
    .thumb-img-wrap { height: 102px; }
    .verdict-box { min-height: 76px; }
    .verdict-text { font-size: 1.8rem; }
  }
  @media (max-width: 1180px) {
    .workspace { grid-template-columns: minmax(320px, 390px) minmax(0, 1fr); }
    .thumb-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .tech-body { grid-template-columns: 1fr; }
  }
  @media (max-width: 920px) {
    .topbar { flex-direction: column; align-items: flex-start; }
    .status-cluster { justify-content: flex-start; }
    .workspace { grid-template-columns: 1fr; }
    .cards-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="app">

  <header class="topbar">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="3" y="3" width="18" height="18" rx="3"/>
          <circle cx="9" cy="9" r="1.5" fill="#fff" stroke="none"/>
          <path d="M21 15l-5-5L5 21"/>
        </svg>
      </div>
      <div>
        <h1>Beyond ProGAN</h1>
        <p class="subtitle">AI-Generated Image Detection</p>
      </div>
    </div>

    <div class="status-cluster">
      <span class="pill pill-init" id="liveStatusPill">
        <span class="dot dot-pulse" id="liveStatusDot"></span>
        <span id="liveStatusText">Initializing…</span>
      </span>
      <span class="pill" id="gpuPill">Hardware: detecting…</span>
      <span class="pill pill-offline" id="offlinePill">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="3" y="11" width="18" height="11" rx="2"/>
          <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
        </svg>
        <span>Offline · Localhost</span>
      </span>
    </div>
  </header>

  <section class="fallback-panel" id="fallbackPanel">
    <h3 id="fallbackBanner">FALLBACK MODE — SAVED VERIFICATION EXAMPLES (NOT LIVE INFERENCE)</h3>
    <p id="fallbackDesc">Live inference is unavailable. Pre-recorded verification scores are displayed for reference only.</p>
    <table class="fb-table">
      <thead>
        <tr><th>Example</th><th>Case</th><th>CLIP ViT-L/14 (saved)</th><th>Fine-tuned ResNet-50 (saved)</th></tr>
      </thead>
      <tbody id="fallbackBody"></tbody>
    </table>
  </section>

  <main class="workspace">
    <!-- Left Column: Input & Preview -->
    <section class="panel" aria-label="Image input">
      <div class="panel-head">
        <h2 class="panel-title">Input Image</h2>
        <span class="panel-caption">In-memory · Pixel-only</span>
      </div>

      <label class="dropzone" id="dropZone" for="fileInput">
        <input type="file" id="fileInput" accept="image/*">
        <div class="drop-inner">
          <div class="drop-icon" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
              <polyline points="17 8 12 3 7 8"/>
              <line x1="12" y1="3" x2="12" y2="15"/>
            </svg>
          </div>
          <div class="drop-text">
            <span class="drop-primary">Drop an image here or click to browse</span>
            <span class="drop-secondary">PNG, JPG, WebP · Never leaves this computer</span>
          </div>
        </div>
      </label>

      <div class="preview-stage" id="previewStage">
        <img id="previewImg" alt="Selected image preview">
        <div class="preview-empty" id="previewEmpty">
          <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.4" opacity="0.55" aria-hidden="true">
            <rect x="3" y="3" width="18" height="18" rx="3"/>
            <circle cx="8.5" cy="8.5" r="1.5"/>
            <polyline points="21 15 16 10 5 21"/>
          </svg>
          <span>Upload an image or choose an example below</span>
        </div>
      </div>

      <div class="preview-meta" id="previewMeta">
        <span class="preview-meta-name" id="previewMetaName">No image selected</span>
        <span class="preview-meta-tag" id="previewMetaTag">—</span>
      </div>

      <div class="inline-alert" id="inlineAlert" role="alert"></div>

      <div class="actions">
        <button type="button" class="btn-primary" id="analyzeBtn" disabled>
          <span class="spinner" aria-hidden="true"></span>
          <span id="analyzeBtnText">Analyze Image</span>
        </button>
        <button type="button" class="btn-secondary" id="resetBtn">Reset</button>
      </div>
    </section>

    <!-- Right Column: Comparison Results -->
    <section class="panel" aria-label="Detector comparison">
      <div class="panel-head">
        <h2 class="panel-title">Detector Comparison</h2>
        <span class="agreement-pill" id="agreementPill"></span>
      </div>

      <div class="cards-grid">
        <article class="model-card" id="card-clean_42_39987">
          <div class="model-header">
            <div class="model-name">CLIP ViT-L/14</div>
            <div class="model-sub">Vision-language linear probe</div>
          </div>
          <div class="verdict-box" id="verdict-box-clean_42_39987">
            <span class="verdict-text idle" id="verdict-clean_42_39987">Awaiting analysis</span>
          </div>
          <div class="margin-wrap">
            <div class="margin-labels">
              <span>REAL</span>
              <span class="lbl-zero">0</span>
              <span>AI-GENERATED</span>
            </div>
            <div class="margin-track" title="Signed decision margin centered at 0 (not a probability)">
              <div class="margin-fill" id="bar-clean_42_39987"></div>
              <div class="margin-center"></div>
            </div>
          </div>
          <div class="metrics">
            <div class="metric-cell">
              <div class="metric-label">Raw decision score</div>
              <div class="metric-val" id="score-clean_42_39987">—</div>
            </div>
            <div class="metric-cell">
              <div class="metric-label">Inference latency</div>
              <div class="metric-val" id="lat-clean_42_39987">—</div>
            </div>
          </div>
        </article>

        <article class="model-card" id="card-B3">
          <div class="model-header">
            <div class="model-name">Fine-tuned ResNet-50</div>
            <div class="model-sub">End-to-end CNN detector</div>
          </div>
          <div class="verdict-box" id="verdict-box-B3">
            <span class="verdict-text idle" id="verdict-B3">Awaiting analysis</span>
          </div>
          <div class="margin-wrap">
            <div class="margin-labels">
              <span>REAL</span>
              <span class="lbl-zero">0</span>
              <span>AI-GENERATED</span>
            </div>
            <div class="margin-track" title="Signed decision margin centered at 0 (not a probability)">
              <div class="margin-fill" id="bar-B3"></div>
              <div class="margin-center"></div>
            </div>
          </div>
          <div class="metrics">
            <div class="metric-cell">
              <div class="metric-label">Raw decision score</div>
              <div class="metric-val" id="score-B3">—</div>
            </div>
            <div class="metric-cell">
              <div class="metric-label">Inference latency</div>
              <div class="metric-val" id="lat-B3">—</div>
            </div>
          </div>
        </article>
      </div>

      <div class="gt-panel" id="gtPanel">
        <div class="gt-left">
          <span style="color: var(--muted); font-size: 0.78rem;">Ground truth (post-prediction):</span>
          <span class="gt-badge" id="gtBadge">—</span>
          <span style="color: var(--text-dim); font-size: 0.78rem;" id="gtDomain"></span>
        </div>
        <div class="gt-outcomes" id="gtOutcomes"></div>
      </div>

      <div class="score-note">
        <strong>Interpretation:</strong> Each detector predicts <strong>AI-GENERATED</strong> when its raw decision score is <code>&ge; 0.0</code> and <strong>REAL</strong> when <code>&lt; 0.0</code>. Scores are uncalibrated signed margins &mdash; <strong>not probabilities</strong> &mdash; and their magnitudes are <strong>not comparable across models</strong>.
      </div>

      <details class="tech-details" id="techDetails">
        <summary>Technical Details</summary>
        <div class="tech-body">
          <div class="tech-row"><span>CLIP probe checkpoint</span><code>clean_42_39987</code></div>
          <div class="tech-row"><span>CNN checkpoint</span><code>B3 (seed 42)</code></div>
          <div class="tech-row"><span>Active compute device</span><code id="tdDevice">—</code></div>
          <div class="tech-row"><span>Total latency</span><code id="tdTotalLat">—</code></div>
          <div class="tech-row"><span>Decoded image</span><code id="tdImage">—</code></div>
          <div class="tech-row"><span>Frozen decision rule</span><code>score &gt;= 0.0 &rarr; AI-Gen</code></div>
          <div class="tech-row"><span>Preprocessing</span><code>RGB · Bicubic 224 · Crop 224</code></div>
          <div class="tech-row"><span>CLIP feature space</span><code>Raw 768-D float32 (no L2 norm)</code></div>
          <div class="tech-row"><span>Artifact SHA-256 check</span><code id="tdChecksums">Pending</code></div>
          <div class="tech-row"><span>Locked split prefix</span><code id="tdSplit">—</code></div>
          <div class="tech-row"><span>Runtime versions</span><code id="tdVersions">—</code></div>
          <div class="tech-row"><span>Example file</span><code id="tdFile">—</code></div>
        </div>
      </details>
    </section>
  </main>

  <!-- Bottom Section: Visible Curated Thumbnails + Expandable All 18 -->
  <section class="examples-panel" aria-label="Built-in example images">
    <div class="examples-head">
      <div class="examples-title-group">
        <h2 class="panel-title">Example Images</h2>
        <span class="panel-caption">Click any thumbnail for live pixel-only inference · Ground truth reveals after prediction</span>
      </div>
      <button type="button" class="btn-toggle" id="toggleAllBtn" aria-expanded="false">Show All 18 Examples</button>
    </div>

    <div class="thumb-grid" id="curatedGrid"></div>

    <div class="all-grid-wrap" id="allGridWrap">
      <p class="all-grid-label">All 18 local verification examples (grouped neutrally by domain)</p>
      <div class="thumb-grid" id="allGrid"></div>
    </div>
  </section>

</div>

<script>
const MODEL_IDS = ["clean_42_39987", "B3"];
let selectedFile = null;
let selectedSample = null; // { filename, ui_label, domain_label }
let isAnalyzing = false;
let healthTimer = null;
let runtimeState = "initializing";
let fallbackLoaded = false;

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showAlert(msg, kind = "error") {
  const el = document.getElementById("inlineAlert");
  if (!msg) {
    el.style.display = "none";
    el.textContent = "";
    el.className = "inline-alert";
    return;
  }
  el.textContent = msg;
  el.className = kind === "warn" ? "inline-alert warn" : "inline-alert";
  el.style.display = "block";
}

function clearResults() {
  const ag = document.getElementById("agreementPill");
  ag.className = "agreement-pill";
  ag.textContent = "";

  MODEL_IDS.forEach(id => {
    document.getElementById(`card-${id}`).className = "model-card";
    const vb = document.getElementById(`verdict-box-${id}`);
    vb.className = "verdict-box";
    const vt = document.getElementById(`verdict-${id}`);
    vt.className = "verdict-text idle";
    vt.textContent = "Awaiting analysis";
    const bar = document.getElementById(`bar-${id}`);
    bar.className = "margin-fill";
    bar.style.width = "0%";
    bar.style.left = "50%";
    document.getElementById(`score-${id}`).textContent = "—";
    document.getElementById(`lat-${id}`).textContent = "—";
  });

  document.getElementById("gtPanel").className = "gt-panel";
  document.getElementById("gtOutcomes").innerHTML = "";
  document.getElementById("tdTotalLat").textContent = "—";
  document.getElementById("tdImage").textContent = "—";
  document.getElementById("tdFile").textContent = "—";
}

function setActiveThumb(filename) {
  document.querySelectorAll(".thumb-card").forEach(btn => {
    btn.classList.toggle("active", Boolean(filename && btn.dataset.filename === filename));
  });
}

function updateAnalyzeEnabled() {
  const btn = document.getElementById("analyzeBtn");
  const hasInput = Boolean(selectedFile || selectedSample);
  btn.disabled = isAnalyzing || !hasInput || runtimeState === "fallback";
}

function selectSample(sample) {
  if (isAnalyzing) return;
  selectedFile = null;
  selectedSample = sample;
  document.getElementById("fileInput").value = "";
  const img = document.getElementById("previewImg");
  img.src = sample.thumbnail_url;
  img.style.display = "block";
  document.getElementById("previewEmpty").style.display = "none";
  document.getElementById("previewMetaName").textContent = `${sample.domain_label} · Built-in Example`;
  document.getElementById("previewMetaTag").textContent = "Ready to analyze";
  setActiveThumb(sample.filename);
  showAlert("");
  clearResults();
  updateAnalyzeEnabled();
}

function selectFile(file) {
  if (isAnalyzing) return;
  if (!file) return;
  if (file.type && !file.type.startsWith("image/")) {
    showAlert("Please select a valid image file (PNG, JPG, WebP, BMP, etc.).");
    return;
  }
  selectedSample = null;
  selectedFile = file;
  setActiveThumb(null);
  const reader = new FileReader();
  reader.onload = ev => {
    const img = document.getElementById("previewImg");
    img.src = ev.target.result;
    img.style.display = "block";
    document.getElementById("previewEmpty").style.display = "none";
  };
  reader.readAsDataURL(file);
  const kb = Math.max(1, Math.round(file.size / 1024));
  document.getElementById("previewMetaName").textContent = file.name;
  document.getElementById("previewMetaTag").textContent = `${kb} KB · Local upload`;
  showAlert("");
  clearResults();
  updateAnalyzeEnabled();
}

function resetAll() {
  if (isAnalyzing) return;
  selectedFile = null;
  selectedSample = null;
  document.getElementById("fileInput").value = "";
  const img = document.getElementById("previewImg");
  img.removeAttribute("src");
  img.style.display = "none";
  document.getElementById("previewEmpty").style.display = "flex";
  document.getElementById("previewMetaName").textContent = "No image selected";
  document.getElementById("previewMetaTag").textContent = "—";
  setActiveThumb(null);
  showAlert("");
  clearResults();
  updateAnalyzeEnabled();
}

function formatGpuLabel(st) {
  if (st.state === "initializing" && !st.runtime_ready) return "Hardware: checking…";
  if (st.cuda_available && st.gpu_name) {
    const gb = st.vram_mb ? (st.vram_mb / 1024).toFixed(1) + " GB VRAM" : "";
    const shortName = st.gpu_name.replace(/^NVIDIA GeForce\s+/i, "");
    return gb ? `${shortName} · ${gb}` : shortName;
  }
  return "CPU Inference";
}

async function pollHealth() {
  const pill = document.getElementById("liveStatusPill");
  const dot = document.getElementById("liveStatusDot");
  const txt = document.getElementById("liveStatusText");
  const gpu = document.getElementById("gpuPill");

  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const st = await r.json();
    runtimeState = st.state || (st.runtime_ready ? "ready" : "fallback");

    gpu.textContent = formatGpuLabel(st);
    document.getElementById("tdChecksums").textContent = st.checksums_verified ? "Verified (OK)" : (st.state === "initializing" ? "Verifying…" : "Failed");
    document.getElementById("tdSplit").textContent = st.split_sha256_prefix || "—";
    if (st.active_device) {
      document.getElementById("tdDevice").textContent = st.active_device.toUpperCase();
    } else if (st.cuda_available) {
      document.getElementById("tdDevice").textContent = "CUDA (lazy load)";
    } else if (st.runtime_ready) {
      document.getElementById("tdDevice").textContent = "CPU (lazy load)";
    }
    if (st.versions && st.versions.torch) {
      document.getElementById("tdVersions").textContent =
        `torch ${st.versions.torch}, torchvision ${st.versions.torchvision || "?"}`;
    }

    if (runtimeState === "ready") {
      pill.className = "pill pill-ready";
      dot.className = "dot";
      txt.textContent = "Live Inference Ready";
      if (healthTimer) { clearTimeout(healthTimer); healthTimer = null; }
      if (st.fallback_reason) {
        showAlert(st.fallback_reason, "warn");
      }
    } else if (runtimeState === "fallback") {
      pill.className = "pill pill-warn";
      dot.className = "dot";
      txt.textContent = "Fallback Mode";
      if (healthTimer) { clearTimeout(healthTimer); healthTimer = null; }
      if (st.error) showAlert(st.error, "warn");
      loadFallback();
    } else {
      pill.className = "pill pill-init";
      dot.className = "dot dot-pulse";
      txt.textContent = "Initializing Runtime…";
      healthTimer = setTimeout(pollHealth, 1000);
    }
    updateAnalyzeEnabled();
  } catch (err) {
    runtimeState = "error";
    pill.className = "pill pill-warn";
    dot.className = "dot";
    txt.textContent = "Status Unavailable";
    showAlert("Unable to reach local server status endpoint: " + err.message, "warn");
    if (healthTimer) { clearTimeout(healthTimer); healthTimer = null; }
  }
}

function makeThumbCard(sample) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "thumb-card";
  btn.dataset.filename = sample.filename;
  btn.title = `${sample.domain_label} — click to run live inference`;
  btn.innerHTML =
    `<div class="thumb-img-wrap">` +
      `<img src="${escapeHtml(sample.thumbnail_url)}" alt="${escapeHtml(sample.domain_label)} example" loading="lazy">` +
    `</div>` +
    `<div class="thumb-meta">` +
      `<span class="thumb-domain">${escapeHtml(sample.ui_label)}</span>` +
      `<span class="thumb-sub">${escapeHtml(sample.ui_subtitle)}</span>` +
    `</div>`;
  btn.addEventListener("click", () => selectSample(sample));
  return btn;
}

async function loadSamples() {
  try {
    const r = await fetch("/api/samples", { cache: "no-store" });
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const data = await r.json();
    const curatedGrid = document.getElementById("curatedGrid");
    const allGrid = document.getElementById("allGrid");
    curatedGrid.innerHTML = "";
    allGrid.innerHTML = "";
    (data.curated || []).forEach(s => curatedGrid.appendChild(makeThumbCard(s)));
    (data.all || []).forEach(s => allGrid.appendChild(makeThumbCard(s)));
    const toggleBtn = document.getElementById("toggleAllBtn");
    toggleBtn.textContent = `Show All ${(data.all || []).length} Examples`;
  } catch (err) {
    showAlert("Failed to load local sample thumbnails: " + err.message, "warn");
  }
}

async function loadFallback() {
  if (fallbackLoaded) return;
  fallbackLoaded = true;
  const panel = document.getElementById("fallbackPanel");
  try {
    const r = await fetch("/api/fallback", { cache: "no-store" });
    if (!r.ok) return;
    const fb = await r.json();
    document.getElementById("fallbackBanner").textContent =
      `FALLBACK MODE — ${fb.banner}`;
    document.getElementById("fallbackDesc").textContent =
      `${fb.note} Source: ${fb.source}`;
    const body = document.getElementById("fallbackBody");
    body.innerHTML = (fb.examples || []).map(ex => {
      const m0 = (ex.models || []).find(x => x.model_id === "clean_42_39987");
      const m1 = (ex.models || []).find(x => x.model_id === "B3");
      const fmt = m => {
        if (!m) return "—";
        const label = m.prediction === "AI-Generated" ? "AI-GENERATED" : "REAL";
        const sign = m.raw_logit >= 0 ? "+" : "";
        return `${label} (${sign}${m.raw_logit.toFixed(4)})`;
      };
      return `<tr>` +
        `<td><code>${escapeHtml(ex.filename)}</code></td>` +
        `<td>${escapeHtml(ex.title)}</td>` +
        `<td>${escapeHtml(fmt(m0))}</td>` +
        `<td>${escapeHtml(fmt(m1))}</td>` +
      `</tr>`;
    }).join("");
    panel.className = "fallback-panel visible";
  } catch (_) {}
}

function renderResults(data) {
  const models = data.models || [];
  if (data.fallback_reason) {
    showAlert(data.fallback_reason, "warn");
  }

  let verdicts = [];
  models.forEach(m => {
    const id = m.model_id;
    const isFake = m.raw_logit >= 0.0;
    const label = isFake ? "AI-GENERATED" : "REAL";
    verdicts.push(label);

    const card = document.getElementById(`card-${id}`);
    card.className = `model-card ${isFake ? "is-fake" : "is-real"}`;

    const vb = document.getElementById(`verdict-box-${id}`);
    vb.className = `verdict-box ${isFake ? "fake" : "real"}`;
    const vt = document.getElementById(`verdict-${id}`);
    vt.className = "verdict-text";
    vt.textContent = label;

    // Smooth bounded visual margin centered at 0 (purely directional, NOT probability).
    const halfWidthPct = Math.min(50, 50 * Math.tanh(Math.abs(m.raw_logit) / 6.0));
    const bar = document.getElementById(`bar-${id}`);
    bar.className = `margin-fill ${isFake ? "fake" : "real"}`;
    if (isFake) {
      bar.style.left = "50%";
      bar.style.width = `${halfWidthPct.toFixed(2)}%`;
    } else {
      bar.style.left = `${(50 - halfWidthPct).toFixed(2)}%`;
      bar.style.width = `${halfWidthPct.toFixed(2)}%`;
    }

    const sign = m.raw_logit >= 0 ? "+" : "";
    document.getElementById(`score-${id}`).textContent = `${sign}${m.raw_logit.toFixed(4)}`;
    document.getElementById(`lat-${id}`).textContent = `${m.latency_ms.toFixed(1)} ms`;
  });

  if (verdicts.length === 2) {
    const ag = document.getElementById("agreementPill");
    if (verdicts[0] === verdicts[1]) {
      ag.className = "agreement-pill agree";
      ag.textContent = "Models Agree";
    } else {
      ag.className = "agreement-pill disagree";
      ag.textContent = "Models Disagree";
    }
  }

  // Technical details
  document.getElementById("tdDevice").textContent = (data.device || "—").toUpperCase();
  document.getElementById("tdTotalLat").textContent = `${Number(data.total_latency_ms || 0).toFixed(1)} ms`;
  document.getElementById("tdImage").textContent = `${data.image_width}×${data.image_height} ${data.image_format} RGB`;
  if (typeof data.checksums_verified === "boolean") {
    document.getElementById("tdChecksums").textContent = data.checksums_verified ? "Verified (OK)" : "Unverified";
  }
  if (data.split_sha256_prefix) {
    document.getElementById("tdSplit").textContent = data.split_sha256_prefix;
  }

  // Post-hoc ground truth: ONLY for built-in examples, NEVER for user uploads.
  const gtPanel = document.getElementById("gtPanel");
  const ref = data.example_reference;
  if (ref && ref.is_builtin) {
    const gtIsFake = ref.ground_truth === "AI-GENERATED";
    const badge = document.getElementById("gtBadge");
    badge.className = `gt-badge ${gtIsFake ? "fake" : "real"}`;
    badge.textContent = ref.ground_truth;
    document.getElementById("gtDomain").textContent = `Domain: ${ref.domain_label}`;
    document.getElementById("tdFile").textContent = ref.filename;

    const outcomes = document.getElementById("gtOutcomes");
    outcomes.innerHTML = models.map(m => {
      const pred = m.raw_logit >= 0.0 ? "AI-GENERATED" : "REAL";
      const ok = pred === ref.ground_truth;
      return `<span class="gt-chip">${escapeHtml(m.display_name)}: ` +
        `<strong class="${ok ? "ok" : "miss"}">${ok ? "✓ Correct" : "✗ Incorrect"}</strong></span>`;
    }).join("");
    gtPanel.className = "gt-panel visible";
  } else {
    gtPanel.className = "gt-panel";
    document.getElementById("tdFile").textContent = "User upload (in-memory)";
  }
}

async function analyze() {
  if (isAnalyzing || (!selectedFile && !selectedSample)) return;
  isAnalyzing = true;
  showAlert("");
  const btn = document.getElementById("analyzeBtn");
  const btnText = document.getElementById("analyzeBtnText");
  const resetBtn = document.getElementById("resetBtn");
  btn.classList.add("loading");
  btn.disabled = true;
  resetBtn.disabled = true;
  btnText.textContent = "Analyzing…";
  document.getElementById("previewMetaTag").textContent = "Running inference…";

  try {
    let resp;
    if (selectedSample) {
      resp = await fetch("/api/predict_sample", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename: selectedSample.filename })
      });
    } else {
      const raw = await selectedFile.arrayBuffer();
      resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: raw
      });
    }
    const payload = await resp.json();
    if (!resp.ok) {
      showAlert(payload.error || `Inference failed (HTTP ${resp.status}).`, resp.status === 503 ? "warn" : "error");
      if (payload.fallback) loadFallback();
      document.getElementById("previewMetaTag").textContent = "Analysis failed";
      return;
    }
    renderResults(payload);
    document.getElementById("previewMetaTag").textContent = `Analyzed · ${Number(payload.total_latency_ms || 0).toFixed(0)} ms`;
  } catch (err) {
    showAlert("Request failed: " + err.message);
    document.getElementById("previewMetaTag").textContent = "Request failed";
  } finally {
    isAnalyzing = false;
    btn.classList.remove("loading");
    btnText.textContent = "Analyze Image";
    resetBtn.disabled = false;
    updateAnalyzeEnabled();
  }
}

// Event bindings
document.getElementById("fileInput").addEventListener("change", e => {
  if (e.target.files && e.target.files[0]) selectFile(e.target.files[0]);
});
document.getElementById("analyzeBtn").addEventListener("click", analyze);
document.getElementById("resetBtn").addEventListener("click", resetAll);

const dropZone = document.getElementById("dropZone");
["dragenter", "dragover"].forEach(evName => {
  dropZone.addEventListener(evName, e => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach(evName => {
  dropZone.addEventListener(evName, e => {
    e.preventDefault();
    e.stopPropagation();
    dropZone.classList.remove("dragover");
  });
});
dropZone.addEventListener("drop", e => {
  if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
    selectFile(e.dataTransfer.files[0]);
  }
});

document.getElementById("toggleAllBtn").addEventListener("click", e => {
  const wrap = document.getElementById("allGridWrap");
  const open = wrap.classList.toggle("open");
  e.currentTarget.setAttribute("aria-expanded", String(open));
  const count = document.getElementById("allGrid").children.length || 18;
  e.currentTarget.textContent = open ? "Hide Extra Examples" : `Show All ${count} Examples`;
});

pollHealth();
loadSamples();
</script>
</body>
</html>
"""


def _load_sample_manifest() -> dict[str, dict[str, str]]:
    paths = get_paths()
    if not paths.demo_manifest.is_file():
        return {}
    out: dict[str, dict[str, str]] = {}
    with open(paths.demo_manifest, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fn = row.get("filename", "")
            if fn and "/" not in fn and "\\" not in fn and (paths.demo_samples_dir / fn).is_file():
                out[fn] = row
    return out


def _build_sample_catalog(manifest: dict[str, dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
    curated: list[dict[str, Any]] = []
    for c in CURATED_DEMO_CASES:
        fn = c["filename"]
        if fn not in manifest:
            continue
        domain = manifest[fn].get("domain", c.get("domain", ""))
        curated.append(
            {
                "filename": fn,
                "ui_label": c["ui_label"],
                "ui_subtitle": c["ui_subtitle"],
                "domain": domain,
                "domain_label": format_domain_label(domain),
                "thumbnail_url": f"/api/sample_image?name={quote(fn)}",
            }
        )

    # Neutral deterministic ordering for the full 18-image gallery (no TP/TN/FP/FN spoilers).
    all_rows = sorted(
        manifest.values(),
        key=lambda r: (format_domain_label(r.get("domain", "")), r.get("id", "")[:8]),
    )
    all_items: list[dict[str, Any]] = []
    for idx, row in enumerate(all_rows, start=1):
        fn = row["filename"]
        domain = row.get("domain", "")
        dlabel = format_domain_label(domain)
        all_items.append(
            {
                "filename": fn,
                "ui_label": dlabel,
                "ui_subtitle": f"Example {idx}",
                "domain": domain,
                "domain_label": dlabel,
                "thumbnail_url": f"/api/sample_image?name={quote(fn)}",
            }
        )
    return {"curated": curated, "all": all_items}


class SafeThreadingHTTPServer(ThreadingHTTPServer):
    """Multi-threaded loopback HTTP server with clean connection shutdown."""

    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def __init__(self, server_address, RequestHandlerClass, worker: SingleThreadInferenceWorker) -> None:
        self.worker = worker
        super().__init__(server_address, RequestHandlerClass)

    def server_close(self) -> None:
        try:
            self.worker.shutdown(timeout=2.0)
        finally:
            super().server_close()


def create_server(host: str = "127.0.0.1", port: int = 8000, prefer_device: str = "auto") -> SafeThreadingHTTPServer:
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Refusing to bind non-loopback host '{host}'. Allowed: {sorted(ALLOWED_HOSTS)}")

    paths = get_paths()
    worker = SingleThreadInferenceWorker(paths=paths, prefer_device=prefer_device)
    manifest = _load_sample_manifest()
    allowed_samples = set(manifest.keys())
    sample_catalog = _build_sample_catalog(manifest)

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.request.settimeout(30.0)
            except OSError:
                pass

        def handle(self) -> None:
            try:
                super().handle()
            except (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def log_message(self, format: str, *args) -> None:
            print(f"[demo] {self.address_string()} - {format % args}", flush=True)

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            cache_control: str = "no-store",
        ) -> None:
            self.close_connection = True
            try:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", cache_control)
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            except (TimeoutError, ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                pass

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(obj, indent=2).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status, cache_control="no-store")

        def _send_html(self, html: str, status: int = 200) -> None:
            self._send_bytes(html.encode("utf-8"), "text/html; charset=utf-8", status=status, cache_control="no-store")

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length", "0").strip()
            length = int(raw_len)
            if length <= 0:
                raise ValueError("Empty request body")
            if length > MAX_UPLOAD_BYTES:
                raise ValueError(f"Image exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")
            data = self.rfile.read(length)
            if not data:
                raise ValueError("Empty request body")
            return data

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(HTML_PAGE)
                return
            if parsed.path == "/favicon.ico":
                self._send_bytes(
                    FAVICON_SVG.encode("utf-8"),
                    "image/svg+xml",
                    status=200,
                    cache_control="public, max-age=86400",
                )
                return
            if parsed.path == "/api/health":
                self._send_json(worker.get_cached_status())
                return
            if parsed.path == "/api/samples":
                self._send_json(sample_catalog)
                return
            if parsed.path == "/api/fallback":
                self._send_json(load_saved_fallback_examples(paths))
                return
            if parsed.path == "/api/sample_image":
                qs = parse_qs(parsed.query)
                name = qs.get("name", [""])[0]
                if name not in allowed_samples:
                    self._send_json({"error": "Unknown sample name"}, status=404)
                    return
                fp = paths.demo_samples_dir / name
                data = fp.read_bytes()
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                self._send_bytes(data, ctype, status=200, cache_control="public, max-age=3600")
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                raw_body = self._read_body()
                if parsed.path == "/api/predict":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" in ctype:
                        payload = json.loads(raw_body.decode("utf-8"))
                        img_bytes = base64.b64decode(payload["image_base64"], validate=True)
                    else:
                        img_bytes = raw_body
                    # Strictly blind pixel-only inference; user uploads have no ground truth.
                    result = worker.predict_bytes(img_bytes)
                    result["example_reference"] = None
                    self._send_json(result)
                    return
                if parsed.path == "/api/predict_sample":
                    payload = json.loads(raw_body.decode("utf-8"))
                    name = str(payload.get("filename", ""))
                    if name not in allowed_samples:
                        self._send_json({"error": "Unknown sample filename"}, status=400)
                        return
                    img_bytes = (paths.demo_samples_dir / name).read_bytes()
                    # Blind pixel-only inference first; attach post-hoc ground truth AFTER inference.
                    result = worker.predict_bytes(img_bytes)
                    mrow = manifest[name]
                    label_int = int(mrow["label"]) if mrow.get("label", "").isdigit() else None
                    result["example_reference"] = {
                        "is_builtin": True,
                        "filename": name,
                        "domain": mrow.get("domain", ""),
                        "domain_label": format_domain_label(mrow.get("domain", "")),
                        "ground_truth": "AI-GENERATED" if label_int == 1 else ("REAL" if label_int == 0 else "UNKNOWN"),
                        "ground_truth_label": label_int,
                    }
                    self._send_json(result)
                    return
                self._send_json({"error": "Not found"}, status=404)
            except InferenceUnavailableError as exc:
                self._send_json(
                    {
                        "error": str(exc),
                        "fallback": load_saved_fallback_examples(paths),
                    },
                    status=503,
                )
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=400)

    return SafeThreadingHTTPServer((host, port), Handler, worker=worker)


def main() -> None:
    parser = argparse.ArgumentParser(description="Beyond ProGAN local offline demo server")
    parser.add_argument("--host", default="127.0.0.1", help="Must be 127.0.0.1 or localhost")
    parser.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    args = parser.parse_args()

    server = create_server(host=args.host, port=args.port, prefer_device=args.device)
    print(f"Beyond ProGAN offline demo running at http://{args.host}:{args.port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
