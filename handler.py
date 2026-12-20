#!/usr/bin/env python3
"""Unified 3-Engine Runpod Serverless Worker for Lucia Caminos Voice.

Engines (selected via `input.engine`, default `"echo_tts"` for 100% backwards compatibility):
  1. `echo_tts`:  Echo-TTS BF16 + Fish S1-DAC (44.1 kHz conversational/whispered voice cloning).
  2. `voxcpm2`:   TCG-VoxCPM2 (48 kHz voice cloning with 16 native non-verbal tags:
                  [breath], [sigh], [gasp], [moan], [hum], [lipsmack], [laugh], ...).
  3. `seed_vc`:   Seed-VC 44.1 kHz F0-conditioned expressive/non-verbal voice conversion
                  (+ optional Demucs htdemucs vocal isolation) converting real breaths,
                  moans, panting, and orgasms into Lucia's exact vocal timbre.
"""

from __future__ import annotations

import base64
import contextlib
import gc
import io
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from functools import partial

sys.path.insert(0, "/app/echo-tts")
sys.path.insert(0, "/app/tcg-voxcpm2")

import librosa
import numpy as np
import runpod
import soundfile as sf
import torch
import torchaudio
import yaml

from inference import (
    load_audio as echo_load_audio,
    load_fish_ae_from_hf,
    load_model_from_hf,
    load_pca_state_from_hf,
    sample_euler_cfg_independent_guidances,
    sample_pipeline,
)
from nv_tags import TAG_TOKENS, to_model_text

ECHO_SR = 44100
_ACTIVE_ENGINE: str | None = None
_ECHO_MODELS = None
_VOXCPM_MODEL = None
_SEEDVC_MODELS: dict[bool, tuple] = {}
_DEMUCS_MODEL = None


def _clear_vram(except_engine: str) -> None:
    """Keep only one engine resident on GPU so peak VRAM stays <10 GB on 24 GB cards."""
    global _ACTIVE_ENGINE, _ECHO_MODELS, _VOXCPM_MODEL, _SEEDVC_MODELS
    if _ACTIVE_ENGINE == except_engine:
        return
    if except_engine != "echo_tts" and _ECHO_MODELS is not None:
        _ECHO_MODELS = None
    if except_engine != "voxcpm2" and _VOXCPM_MODEL is not None:
        _VOXCPM_MODEL = None
    if except_engine != "seed_vc" and _SEEDVC_MODELS:
        _SEEDVC_MODELS.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _ACTIVE_ENGINE = except_engine


def _get_echo_models():
    global _ECHO_MODELS
    _clear_vram("echo_tts")
    if _ECHO_MODELS is not None:
        return _ECHO_MODELS
    t0 = time.time()
    print(f"[echo-tts] Loading Echo-TTS BF16 + Fish S1-DAC (cuda={torch.cuda.is_available()})...", flush=True)
    model = load_model_from_hf(delete_blockwise_modules=True)
    fish_ae = load_fish_ae_from_hf()
    pca_state = load_pca_state_from_hf()
    print(f"[echo-tts] Ready in {time.time() - t0:.2f}s", flush=True)
    _ECHO_MODELS = (model, fish_ae, pca_state)
    return _ECHO_MODELS


def _get_voxcpm_model():
    global _VOXCPM_MODEL
    _clear_vram("voxcpm2")
    if _VOXCPM_MODEL is not None:
        return _VOXCPM_MODEL
    t0 = time.time()
    print("[voxcpm2] Loading airguoqiang/TCG-VoxCPM2 (48 kHz NV-tag TTS)...", flush=True)
    from voxcpm import VoxCPM

    _VOXCPM_MODEL = VoxCPM.from_pretrained(
        hf_model_id="airguoqiang/TCG-VoxCPM2",
        load_denoiser=False,
        optimize=False,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    print(f"[voxcpm2] Ready in {time.time() - t0:.2f}s", flush=True)
    return _VOXCPM_MODEL


def _get_seedvc_models(f0_condition: bool = True):
    global _SEEDVC_MODELS
    _clear_vram("seed_vc")
    if f0_condition in _SEEDVC_MODELS:
        return _SEEDVC_MODELS[f0_condition]
    # Clear the other variant if loaded
    _SEEDVC_MODELS.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    t0 = time.time()
    print(f"[seed-vc] Loading Seed-VC (f0_condition={f0_condition})...", flush=True)
    if "/app/seed-vc" not in sys.path:
        sys.path.insert(0, "/app/seed-vc")

    prev_cwd = os.getcwd()
    os.chdir("/app/seed-vc")
    try:
        from huggingface_hub import hf_hub_download
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from transformers import AutoFeatureExtractor, WhisperModel

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt_dir = "/app/seed-vc/checkpoints"

        if f0_condition:
            dit_ckpt = hf_hub_download(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
                cache_dir=ckpt_dir,
            )
            dit_cfg = hf_hub_download(
                "Plachta/Seed-VC",
                "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
                cache_dir=ckpt_dir,
            )
            from modules.rmvpe import RMVPE

            rmvpe_path = hf_hub_download("lj1995/VoiceConversionWebUI", "rmvpe.pt", cache_dir=ckpt_dir)
            f0_extractor = RMVPE(rmvpe_path, is_half=False, device=device)
            f0_fn = f0_extractor.infer_from_audio
        else:
            dit_ckpt = hf_hub_download(
                "Plachta/Seed-VC",
                "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                cache_dir=ckpt_dir,
            )
            dit_cfg = hf_hub_download(
                "Plachta/Seed-VC",
                "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
                cache_dir=ckpt_dir,
            )
            f0_fn = None

        config = yaml.safe_load(open(dit_cfg, "r"))
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        model = build_model(model_params, stage="DiT")
        sr = config["preprocess_params"]["sr"]

        model, _, _, _ = load_checkpoint(
            model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for key in model:
            model[key].eval().to(device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        campplus_ckpt = hf_hub_download("funasr/campplus", "campplus_cn_common.bin", cache_dir=ckpt_dir)
        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_ckpt, map_location="cpu", weights_only=False))
        campplus_model.eval().to(device)

        bigvgan_name = model_params.vocoder.name
        bigvgan_cfg = hf_hub_download(bigvgan_name, "config.json")
        bigvgan_ckpt = hf_hub_download(bigvgan_name, "bigvgan_generator.pt")
        h = bigvgan.load_hparams_from_json(bigvgan_cfg)
        vocoder_fn = bigvgan.BigVGAN(h, use_cuda_kernel=False)
        ckpt_dict = torch.load(bigvgan_ckpt, map_location="cpu", weights_only=False)
        try:
            vocoder_fn.load_state_dict(ckpt_dict["generator"])
            vocoder_fn.remove_weight_norm()
        except RuntimeError:
            vocoder_fn.remove_weight_norm()
            vocoder_fn.load_state_dict(ckpt_dict["generator"])
        vocoder_fn = vocoder_fn.eval().to(device)

        whisper_name = model_params.speech_tokenizer.name
        whisper_dtype = torch.float16 if device.type == "cuda" else torch.float32
        whisper_model = WhisperModel.from_pretrained(whisper_name, torch_dtype=whisper_dtype).to(device)
        del whisper_model.decoder
        whisper_fe = AutoFeatureExtractor.from_pretrained(whisper_name)

        def semantic_fn(waves_16k):
            ori_inputs = whisper_fe(
                [waves_16k.squeeze(0).cpu().numpy()],
                return_tensors="pt",
                return_attention_mask=True,
            )
            ori_feats = whisper_model._mask_input_features(
                ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
            ).to(device)
            with torch.no_grad():
                ori_out = whisper_model.encoder(
                    ori_feats.to(whisper_model.encoder.dtype),
                    head_mask=None,
                    output_attentions=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
            s_ori = ori_out.last_hidden_state.to(torch.float32)
            return s_ori[:, : waves_16k.size(-1) // 320 + 1]

        mel_fn_args = {
            "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
            "win_size": config["preprocess_params"]["spect_params"]["win_length"],
            "hop_size": config["preprocess_params"]["spect_params"]["hop_length"],
            "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
            "sampling_rate": sr,
            "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
            "fmax": None if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
            "center": False,
        }
        from modules.audio import mel_spectrogram

        mel_fn = lambda x: mel_spectrogram(x, **mel_fn_args)
        bundle = (model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args)
        _SEEDVC_MODELS[f0_condition] = bundle
        print(f"[seed-vc] Ready (sr={sr}) in {time.time() - t0:.2f}s", flush=True)
        return bundle
    finally:
        os.chdir(prev_cwd)


def _isolate_vocals_demucs(wav_mono: np.ndarray, sr: int) -> np.ndarray:
    """Strip background room noise / vibrator buzz cleanly via htdemucs vocals stem before VC."""
    global _DEMUCS_MODEL
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if _DEMUCS_MODEL is None:
        _DEMUCS_MODEL = get_model("htdemucs").to(device).eval()
    dm_sr = _DEMUCS_MODEL.samplerate
    wav_t = torch.from_numpy(wav_mono).float().unsqueeze(0)
    if sr != dm_sr:
        wav_t = torchaudio.functional.resample(wav_t, sr, dm_sr)
    stereo = wav_t.repeat(2, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        sources = apply_model(_DEMUCS_MODEL, stereo, shifts=1, split=True, overlap=0.25, progress=False)[0]
    vocal_idx = _DEMUCS_MODEL.sources.index("vocals")
    vocals = sources[vocal_idx].mean(dim=0, keepdim=True).cpu()
    if dm_sr != sr:
        vocals = torchaudio.functional.resample(vocals, dm_sr, sr)
    out = vocals.squeeze(0).numpy().astype(np.float32)
    # If Demucs stripped everything (e.g. ultra-soft pure breath), fall back to original audio
    if float(np.max(np.abs(out))) < 0.01:
        return wav_mono
    return out


def _load_audio_mono(path: str, target_sr: int) -> np.ndarray:
    """Decode any audio container (.wav, .m4a, .mp3, .ogg, .mp4) cleanly to mono float32 at target_sr."""
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sr != target_sr:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
        return np.asarray(mono, dtype=np.float32)
    except Exception:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", path, "-ac", "1", "-ar", str(target_sr), "-f", "f32le", "-"],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _decode_b64_to_tmp(b64_data: str, suffix: str = ".wav") -> str:
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    raw = base64.b64decode(b64_data)
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(raw)
    return path


def _encode_wav(audio: np.ndarray, sr: int) -> tuple[str, float]:
    audio = np.asarray(audio, dtype=np.float32).squeeze()
    if audio.ndim > 1:
        audio = audio.mean(axis=0)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > 0.98:
        audio = audio * (0.95 / peak)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii"), len(audio) / float(sr)


def _split_long_text(text: str, max_chars: int = 340) -> list[str]:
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
    est = int(len(text) * 1.9) + 128
    snapped = ((est + 31) // 32) * 32
    return max(256, min(640, snapped))


def _handle_echo_tts(inp: dict) -> dict:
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
    seed = int(seed) if seed is not None else (int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF)
    requested_seq_len = inp.get("sequence_length", None)
    pause_ms = int(inp.get("interval_silence", 140))

    ref_path = None
    try:
        t0 = time.time()
        model, fish_ae, pca_state = _get_echo_models()
        ref_path = _decode_b64_to_tmp(ref_b64, suffix=ref_ext)
        spk_audio = echo_load_audio(ref_path).cuda()

        chunks = _split_long_text(text)
        wav_parts: list[np.ndarray] = []
        silence_gap = np.zeros(int(ECHO_SR * max(0, pause_ms) / 1000.0), dtype=np.float32)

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
        audio_b64, dur_sec = _encode_wav(full_audio, ECHO_SR)
        return {
            "ok": True,
            "engine": "echo_tts_base_bf16",
            "audio_b64": audio_b64,
            "sample_rate": ECHO_SR,
            "duration_sec": round(dur_sec, 3),
            "elapsed_sec": round(time.time() - t0, 3),
            "seed": seed,
            "chunks": len(chunks),
        }
    finally:
        if ref_path and os.path.exists(ref_path):
            try:
                os.unlink(ref_path)
            except OSError:
                pass


def _handle_voxcpm2(inp: dict) -> dict:
    text = (inp.get("text") or "").strip()
    if not text:
        return {"ok": False, "error": "Missing required input field: text"}
    ref_b64 = inp.get("ref_audio_b64")
    ref_ext = inp.get("ref_audio_ext") or ".wav"
    if not ref_ext.startswith("."):
        ref_ext = "." + ref_ext

    prompt_b64 = inp.get("prompt_audio_b64")
    prompt_text = inp.get("prompt_text")
    cfg_value = float(inp.get("cfg_value", inp.get("cfg_scale_text", 2.0)))
    steps = int(inp.get("inference_timesteps", inp.get("num_steps", 12)))
    max_len = int(inp.get("max_len", 600))
    seed = inp.get("seed", None)
    seed = int(seed) if seed is not None else (int.from_bytes(os.urandom(4), "little") & 0x7FFFFFFF)

    ref_path = None
    prompt_path = None
    try:
        t0 = time.time()
        model = _get_voxcpm_model()
        sr = int(model.tts_model.sample_rate)
        if ref_b64:
            ref_path = _decode_b64_to_tmp(ref_b64, suffix=ref_ext)
        if prompt_b64:
            prompt_path = _decode_b64_to_tmp(prompt_b64, suffix=".wav")

        model_text, unknown_tags = to_model_text(text)
        torch.manual_seed(seed)
        wav = model.generate(
            text=model_text,
            reference_wav_path=ref_path,
            prompt_wav_path=prompt_path,
            prompt_text=prompt_text,
            cfg_value=cfg_value,
            inference_timesteps=steps,
            max_len=max_len,
            normalize=False,
            denoise=False,
        )
        audio_b64, dur_sec = _encode_wav(wav, sr)
        return {
            "ok": True,
            "engine": "tcg_voxcpm2_48k",
            "audio_b64": audio_b64,
            "sample_rate": sr,
            "duration_sec": round(dur_sec, 3),
            "elapsed_sec": round(time.time() - t0, 3),
            "seed": seed,
            "model_text": model_text,
            "unknown_tags": unknown_tags,
            "supported_tags": sorted(TAG_TOKENS.keys()),
        }
    finally:
        for p in (ref_path, prompt_path):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    out = chunk2.copy()
    n = min(len(out), overlap)
    out[:n] = out[:n] * fade_in[:n] + chunk1[-overlap : -overlap + n] * fade_out[:n]
    return out


@torch.no_grad()
def _handle_seed_vc(inp: dict) -> dict:
    src_b64 = inp.get("source_audio_b64")
    ref_b64 = inp.get("ref_audio_b64")
    if not src_b64 or not ref_b64:
        return {"ok": False, "error": "seed_vc requires source_audio_b64 and ref_audio_b64"}

    src_ext = inp.get("source_audio_ext") or ".wav"
    ref_ext = inp.get("ref_audio_ext") or ".wav"
    if not src_ext.startswith("."):
        src_ext = "." + src_ext
    if not ref_ext.startswith("."):
        ref_ext = "." + ref_ext

    f0_condition = bool(inp.get("f0_condition", True))
    auto_f0_adjust = bool(inp.get("auto_f0_adjust", True))
    pitch_shift = int(inp.get("semi_tone_shift", 0))
    diffusion_steps = int(inp.get("diffusion_steps", 35))
    length_adjust = float(inp.get("length_adjust", 1.0))
    cfg_rate = float(inp.get("inference_cfg_rate", 0.7))
    isolate_vocals = bool(inp.get("isolate_vocals", True))

    src_path = None
    ref_path = None
    try:
        t0 = time.time()
        model, semantic_fn, f0_fn, vocoder_fn, campplus_model, mel_fn, mel_fn_args = _get_seedvc_models(
            f0_condition=f0_condition
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sr = int(mel_fn_args["sampling_rate"])
        hop_length = int(mel_fn_args["hop_size"])

        src_path = _decode_b64_to_tmp(src_b64, suffix=src_ext)
        ref_path = _decode_b64_to_tmp(ref_b64, suffix=ref_ext)

        source_np = _load_audio_mono(src_path, sr)
        ref_np = _load_audio_mono(ref_path, sr)

        if isolate_vocals:
            source_np = _isolate_vocals_demucs(source_np, sr)

        source_audio = torch.tensor(source_np).unsqueeze(0).float().to(device)
        ref_audio = torch.tensor(ref_np[: sr * 25]).unsqueeze(0).float().to(device)

        converted_16k = torchaudio.functional.resample(source_audio, sr, 16000)
        if converted_16k.size(-1) <= 16000 * 30:
            s_alt = semantic_fn(converted_16k)
        else:
            ov = 5
            s_list = []
            buf = None
            pos = 0
            while pos < converted_16k.size(-1):
                if buf is None:
                    ch = converted_16k[:, pos : pos + 16000 * 30]
                else:
                    ch = torch.cat([buf, converted_16k[:, pos : pos + 16000 * (30 - ov)]], dim=-1)
                s_c = semantic_fn(ch)
                s_list.append(s_c if pos == 0 else s_c[:, 50 * ov :])
                buf = ch[:, -16000 * ov :]
                pos += 30 * 16000 if pos == 0 else ch.size(-1) - 16000 * ov
            s_alt = torch.cat(s_list, dim=1)

        ori_16k = torchaudio.functional.resample(ref_audio, sr, 16000)
        s_ori = semantic_fn(ori_16k)

        mel = mel_fn(source_audio)
        mel2 = mel_fn(ref_audio)
        target_lengths = torch.LongTensor([int(mel.size(2) * length_adjust)]).to(device)
        target2_lengths = torch.LongTensor([mel2.size(2)]).to(device)

        feat2 = torchaudio.compliance.kaldi.fbank(ori_16k, num_mel_bins=80, dither=0, sample_frequency=16000)
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus_model(feat2.unsqueeze(0))

        if f0_condition and f0_fn is not None:
            f0_ori = torch.from_numpy(f0_fn(ori_16k[0], thred=0.03)).to(device)[None]
            f0_alt = torch.from_numpy(f0_fn(converted_16k[0], thred=0.03)).to(device)[None]
            voiced_ori = f0_ori[f0_ori > 1]
            voiced_alt = f0_alt[f0_alt > 1]
            log_f0_alt = torch.log(f0_alt + 1e-5)
            shifted_log = log_f0_alt.clone()
            if auto_f0_adjust and len(voiced_ori) > 0 and len(voiced_alt) > 0:
                med_ori = torch.median(torch.log(voiced_ori + 1e-5))
                med_alt = torch.median(torch.log(voiced_alt + 1e-5))
                shifted_log[f0_alt > 1] = log_f0_alt[f0_alt > 1] - med_alt + med_ori
            shifted_f0 = torch.exp(shifted_log)
            if pitch_shift != 0:
                shifted_f0[f0_alt > 1] = shifted_f0[f0_alt > 1] * (2.0 ** (pitch_shift / 12.0))
        else:
            f0_ori = None
            shifted_f0 = None

        cond, *_ = model.length_regulator(s_alt, ylens=target_lengths, n_quantizers=3, f0=shifted_f0)
        prompt_cond, *_ = model.length_regulator(s_ori, ylens=target2_lengths, n_quantizers=3, f0=f0_ori)

        max_ctx = (sr // hop_length) * 30
        ov_frames = 16
        ov_wave = ov_frames * hop_length
        max_src = max_ctx - mel2.size(2)

        processed = 0
        chunks_out: list[np.ndarray] = []
        prev_tail = None
        while processed < cond.size(1):
            c_chunk = cond[:, processed : processed + max_src]
            is_last = processed + max_src >= cond.size(1)
            cat_cond = torch.cat([prompt_cond, c_chunk], dim=1)
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if device.type == "cuda"
                else contextlib.nullcontext()
            )
            with amp_ctx:
                vc_tgt = model.cfm.inference(
                    cat_cond,
                    torch.LongTensor([cat_cond.size(1)]).to(device),
                    mel2,
                    style2,
                    None,
                    diffusion_steps,
                    inference_cfg_rate=cfg_rate,
                )
                vc_tgt = vc_tgt[:, :, mel2.size(-1) :]
            vc_wave = vocoder_fn(vc_tgt.float()).squeeze().cpu().numpy()
            if processed == 0:
                if is_last:
                    chunks_out.append(vc_wave)
                    break
                chunks_out.append(vc_wave[:-ov_wave])
                prev_tail = vc_wave[-ov_wave:]
            elif is_last:
                chunks_out.append(_crossfade(prev_tail, vc_wave, ov_wave))
                break
            else:
                chunks_out.append(_crossfade(prev_tail, vc_wave[:-ov_wave], ov_wave))
                prev_tail = vc_wave[-ov_wave:]
            processed += vc_tgt.size(2) - ov_frames

        full_audio = np.concatenate(chunks_out) if len(chunks_out) > 1 else chunks_out[0]
        audio_b64, dur_sec = _encode_wav(full_audio, sr)
        return {
            "ok": True,
            "engine": "seed_vc_f0_44k" if f0_condition else "seed_vc_22k",
            "audio_b64": audio_b64,
            "sample_rate": sr,
            "duration_sec": round(dur_sec, 3),
            "elapsed_sec": round(time.time() - t0, 3),
            "isolate_vocals": isolate_vocals,
            "f0_condition": f0_condition,
            "auto_f0_adjust": auto_f0_adjust,
            "semi_tone_shift": pitch_shift,
        }
    finally:
        for p in (src_path, ref_path):
            if p and os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    engine = (inp.get("engine") or "echo_tts").strip().lower()
    try:
        if engine in ("echo_tts", "echo"):
            return _handle_echo_tts(inp)
        if engine in ("voxcpm2", "tcg_voxcpm2", "nv_tts"):
            return _handle_voxcpm2(inp)
        if engine in ("seed_vc", "seedvc", "vc"):
            return _handle_seed_vc(inp)
        return {"ok": False, "error": f"Unknown engine: {engine}. Supported: echo_tts, voxcpm2, seed_vc"}
    except Exception as exc:
        traceback.print_exc()
        return {"ok": False, "error": str(exc)}


if __name__ == "__main__":
    _get_echo_models()
    runpod.serverless.start({"handler": handler})
