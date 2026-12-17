#!/usr/bin/env python3
"""Runpod Serverless Queue Handler for Echo-TTS (44.1 kHz Diffusion Voice Cloning)."""

from __future__ import annotations

import base64
import io
import os
import re
import sys
import tempfile
import time
import traceback
from functools import partial

sys.path.insert(0, "/app/echo-tts")

import numpy as np
import runpod
import soundfile as sf
import torch

from inference import (
    load_audio,
    load_fish_ae_from_hf,
    load_model_from_hf,
    load_pca_state_from_hf,
    sample_euler_cfg_independent_guidances,
    sample_pipeline,
)

SAMPLE_RATE = 44100
_MODELS = None


def _get_models():
    global _MODELS
    if _MODELS is not None:
        return _MODELS
    t0 = time.time()
    print(f"[echo-tts] Loading Echo-TTS BF16 + Fish S1-DAC (cuda={torch.cuda.is_available()})...", flush=True)
    model = load_model_from_hf(delete_blockwise_modules=True)
    fish_ae = load_fish_ae_from_hf()
    pca_state = load_pca_state_from_hf()
    print(f"[echo-tts] Ready in {time.time() - t0:.2f}s", flush=True)
    _MODELS = (model, fish_ae, pca_state)
    return _MODELS


def _decode_b64_to_tmp(b64_data: str, suffix: str = ".wav") -> str:
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    raw = base64.b64decode(b64_data)
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return path


def _split_long_text(text: str, max_chars: int = 340) -> list[str]:
    """Split very long scripts (>~22s) on sentence boundaries so Echo-TTS never truncates past 30s."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?…])\s+", text)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if not sent:
            continue
        if cur and len(cur) + 1 + len(sent) > max_chars:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip() if cur else sent
    if cur:
        chunks.append(cur)
    return chunks or [text]


def _pick_sequence_length(text: str, requested: int | None) -> int:
    if requested is not None:
        return max(128, min(640, int(requested)))
    # ~15 chars/sec spoken -> 640 frames ~= 30s (~21.3 frames/sec). Add generous headroom;
    # sample_pipeline auto-crops at the exact flattening point so extra headroom never adds dead air.
    est = int(len(text) * 1.9) + 128
    snapped = ((est + 31) // 32) * 32
    return max(256, min(640, snapped))


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    text = (inp.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "Missing required input field: text"}

    ref_b64 = inp.get("ref_audio_b64")
    if not ref_b64:
        return {"ok": False, "error": "Missing required input field: ref_audio_b64"}

    ref_ext = inp.get("ref_audio_ext") or ".wav"
    if not ref_ext.startswith("."):
        ref_ext = "." + ref_ext

    num_steps = int(inp.get("num_steps", 40))
    cfg_scale_text = float(inp.get("cfg_scale_text", 3.0))
    cfg_scale_speaker = float(inp.get("cfg_scale_speaker", 8.0))
    cfg_min_t = float(inp.get("cfg_min_t", 0.5))
    cfg_max_t = float(inp.get("cfg_max_t", 1.0))
    speaker_kv_scale = inp.get("speaker_kv_scale", None)
    if speaker_kv_scale is not None:
        speaker_kv_scale = float(speaker_kv_scale)
    seed = inp.get("seed", None)
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF
    else:
        seed = int(seed)
    requested_seq_len = inp.get("sequence_length", None)
    pause_ms = int(inp.get("interval_silence", 140))

    ref_path = None
    try:
        t0 = time.time()
        model, fish_ae, pca_state = _get_models()
        ref_path = _decode_b64_to_tmp(ref_b64, suffix=ref_ext)
        spk_audio = load_audio(ref_path).cuda()

        chunks = _split_long_text(text)
        wav_parts: list[np.ndarray] = []
        silence_gap = np.zeros(int(SAMPLE_RATE * max(0, pause_ms) / 1000.0), dtype=np.float32)

        for idx, chunk in enumerate(chunks):
            prompt = chunk if re.match(r"^\[S\d+\]", chunk) else f"[S1] {chunk}"
            seq_len = _pick_sequence_length(chunk, requested_seq_len)
            sample_fn = partial(
                sample_euler_cfg_independent_guidances,
                num_steps=num_steps,
                cfg_scale_text=cfg_scale_text,
                cfg_scale_speaker=cfg_scale_speaker,
                cfg_min_t=cfg_min_t,
                cfg_max_t=cfg_max_t,
                truncation_factor=None,
                rescale_k=None,
                rescale_sigma=None,
                speaker_kv_scale=speaker_kv_scale,
                speaker_kv_max_layers=None,
                speaker_kv_min_t=None,
                sequence_length=seq_len,
            )
            audio_out, _norm_text = sample_pipeline(
                model=model,
                fish_ae=fish_ae,
                pca_state=pca_state,
                sample_fn=sample_fn,
                text_prompt=prompt,
                speaker_audio=spk_audio,
                rng_seed=seed + idx,
            )
            arr = audio_out.detach().cpu().float().squeeze().numpy()
            if arr.ndim > 1:
                arr = arr.mean(axis=0)
            wav_parts.append(arr)
            if idx + 1 < len(chunks) and len(silence_gap) > 0:
                wav_parts.append(silence_gap)

        full_audio = np.concatenate(wav_parts) if len(wav_parts) > 1 else wav_parts[0]
        # Gentle peak safety normalize only if near clipping (>0.98)
        peak = float(np.max(np.abs(full_audio))) if len(full_audio) else 0.0
        if peak > 0.98:
            full_audio = full_audio * (0.95 / peak)

        buf = io.BytesIO()
        sf.write(buf, full_audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
        wav_bytes = buf.getvalue()
        dur_sec = len(full_audio) / float(SAMPLE_RATE)
        elapsed = time.time() - t0

        return {
            "ok": True,
            "engine": "echo_tts_base_bf16",
            "audio_b64": base64.b64encode(wav_bytes).decode("ascii"),
            "sample_rate": SAMPLE_RATE,
            "duration_sec": round(dur_sec, 3),
            "elapsed_sec": round(elapsed, 3),
            "seed": seed,
            "chunks": len(chunks),
        }
    except Exception as exc:
        traceback.print_exc()
        return {"ok": False, "error": str(exc)}
    finally:
        if ref_path and os.path.exists(ref_path):
            try:
                os.unlink(ref_path)
            except OSError:
                pass


if __name__ == "__main__":
    # Warm weights at container boot so FlashBoot snapshots the loaded GPU model!
    _get_models()
    runpod.serverless.start({"handler": handler})
