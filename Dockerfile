FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_CACHE=/app/hf_cache/hub \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TORCH_HOME=/app/torch_cache

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libsndfile1 \
        ffmpeg \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Clone Echo-TTS, TCG-VoxCPM2 (for nv_tags.py), and Seed-VC
RUN git clone --depth 1 https://github.com/jordandare/echo-tts.git /app/echo-tts \
    && git clone --depth 1 https://github.com/coding-sharks/TCG-VoxCPM2.git /app/tcg-voxcpm2 \
    && git clone --depth 1 https://github.com/Plachtaa/seed-vc.git /app/seed-vc

# 2. Install unified runtime dependencies for Echo-TTS + TCG-VoxCPM2 + Seed-VC + Demucs vocal isolation
#    Install voxcpm without heavy gradio/spaces/datasets bloat, plus exact runtime deps for all 3 engines.
RUN pip install --no-cache-dir \
        huggingface-hub \
        hf_transfer \
        numpy \
        scipy \
        safetensors \
        einops \
        soundfile \
        librosa \
        transformers \
        accelerate \
        munch \
        pyyaml \
        inflect \
        addict \
        wetext \
        argbind \
        pydantic \
        tqdm \
        simplejson \
        sortedcontainers \
        matplotlib \
        julius \
        flatten-dict \
        rich \
        protobuf \
        ffmpy \
        importlib-resources \
        pyloudnorm \
        ipython \
        pystoi \
        torch-stoi \
        markdown2 \
        randomname \
        tensorboard \
        pydub \
        demucs \
        runpod \
    && pip install --no-cache-dir --no-deps \
        voxcpm==2.0.3 \
        descript-audio-codec==1.0.0 \
        descript-audiotools==0.7.2

# 3. Patch Echo-TTS inference.py to use soundfile instead of torchcodec (zero ABI issues)
RUN python - <<'PY'
from pathlib import Path
inf = Path("/app/echo-tts/inference.py")
txt = inf.read_text(encoding="utf-8")
old = "from torchcodec.decoders import AudioDecoder"
assert old in txt, "AudioDecoder import not found in inference.py"
replacement = (
    "import soundfile as _sf\n"
    "class AudioDecoder:\n"
    "    def __init__(self, path):\n"
    "        data, sr = _sf.read(path, dtype='float32', always_2d=True)\n"
    "        self._t = torch.from_numpy(data.T)\n"
    "        self._sr = sr\n"
    "        self.metadata = type('M', (), {'sample_rate': sr, 'num_channels': data.shape[1]})()\n"
    "    def _wrap(self, d):\n"
    "        class _S:\n"
    "            def __init__(self, data, sr): self.data, self.sample_rate = data, sr\n"
    "        return _S(d, self._sr)\n"
    "    def get_all_samples(self):\n"
    "        return self._wrap(self._t)\n"
    "    def get_samples_played_in_range(self, start_seconds=0.0, stop_seconds=None):\n"
    "        s = int(start_seconds * self._sr)\n"
    "        e = None if stop_seconds is None else int(stop_seconds * self._sr)\n"
    "        return self._wrap(self._t[:, s:e])\n"
)
inf.write_text(txt.replace(old, replacement, 1), encoding="utf-8")
PY

# 4. Bake ALL weights for offline FlashBoot cold starts:
#    - Echo-TTS + Fish S1-DAC (~5.6 GB)
#    - TCG-VoxCPM2 48 kHz NV-tag TTS (~5.0 GB)
#    - Seed-VC 44.1 kHz F0 expressive VC + 22 kHz speech VC + RMVPE + CAMPPlus + BigVGAN + Whisper-Small (~2.2 GB)
#    - Demucs htdemucs vocal separator (~84 MB)
RUN python - <<'PY'
import os
from huggingface_hub import hf_hub_download, snapshot_download

# Echo-TTS
for repo, fname in [
    ("jordand/echo-tts-base", "pytorch_model.safetensors"),
    ("jordand/echo-tts-base", "pca_state.safetensors"),
    ("jordand/fish-s1-dac-min", "pytorch_model.safetensors"),
]:
    p = hf_hub_download(repo, fname)
    print(f"[bake] {repo}/{fname} -> {p}", flush=True)

# TCG-VoxCPM2 (48 kHz voice cloning with 16 native [moan]/[gasp]/[breath]/[sigh] tags)
p = snapshot_download("airguoqiang/TCG-VoxCPM2")
print(f"[bake] airguoqiang/TCG-VoxCPM2 -> {p}", flush=True)

# Seed-VC checkpoints (cached into /app/seed-vc/checkpoints so load_custom_model_from_hf hits local cache)
ckpt_dir = "/app/seed-vc/checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
for repo, fname in [
    ("Plachta/Seed-VC", "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"),
    ("Plachta/Seed-VC", "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml"),
    ("Plachta/Seed-VC", "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth"),
    ("Plachta/Seed-VC", "config_dit_mel_seed_uvit_whisper_small_wavenet.yml"),
    ("lj1995/VoiceConversionWebUI", "rmvpe.pt"),
    ("funasr/campplus", "campplus_cn_common.bin"),
]:
    p = hf_hub_download(repo, fname, cache_dir=ckpt_dir)
    print(f"[bake] {repo}/{fname} -> {p}", flush=True)

for repo in [
    "nvidia/bigvgan_v2_44khz_128band_512x",
    "nvidia/bigvgan_v2_22khz_80band_256x",
    "openai/whisper-small",
]:
    p = snapshot_download(repo)
    print(f"[bake] {repo} -> {p}", flush=True)

# Demucs vocal separator (~84 MB)
from demucs.pretrained import get_model
_ = get_model("htdemucs")
print("[bake] demucs htdemucs cached", flush=True)
PY

ENV HF_HUB_OFFLINE=1

# 5. Build-time offline import smoke test across all 3 engines
RUN python - <<'PY'
import sys
sys.path.insert(0, "/app/echo-tts")
sys.path.insert(0, "/app/tcg-voxcpm2")
sys.path.insert(0, "/app/seed-vc")
import inference as echo_inf
from voxcpm import VoxCPM
from nv_tags import to_model_text, TAG_TOKENS
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.rmvpe import RMVPE
from modules.campplus.DTDNN import CAMPPlus
from modules.bigvgan import bigvgan
from modules.audio import mel_spectrogram
import modules.flow_matching, modules.length_regulator, modules.diffusion_transformer, modules.wavenet
import dac, pydub
from dac.nn.layers import Snake1d
from demucs.pretrained import get_model
txt, unk = to_model_text("[breath] Mmm... [moan] right there [gasp]")
assert not unk, f"Unknown tags: {unk}"
print("[smoke] ALL 3 ENGINES + DEMUCS VERIFIED:", txt, flush=True)
PY

COPY handler.py /app/handler.py

# 6. End-to-end offline Seed-VC + htdemucs + BigVGAN + .m4a decode smoke test (runs on top layer only -> 100% cache hit above)
RUN python - <<'PY'
import base64, subprocess, tempfile, numpy as np, soundfile as sf
import handler

sr = 44100
t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False, dtype=np.float32)
sig = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

with tempfile.TemporaryDirectory() as td:
    ref_wav = f"{td}/ref.wav"
    src_wav = f"{td}/src.wav"
    src_m4a = f"{td}/src.m4a"
    sf.write(ref_wav, sig, sr)
    sf.write(src_wav, sig, sr)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src_wav, "-c:a", "aac", src_m4a], check=True)
    res = handler._handle_seed_vc({
        "source_audio_b64": base64.b64encode(open(src_m4a, "rb").read()).decode("ascii"),
        "source_audio_ext": ".m4a",
        "ref_audio_b64": base64.b64encode(open(ref_wav, "rb").read()).decode("ascii"),
        "ref_audio_ext": ".wav",
        "f0_condition": True,
        "isolate_vocals": True,
        "diffusion_steps": 2,
    })
    assert res.get("ok"), f"Seed-VC smoke test failed: {res}"
    wav_bytes = base64.b64decode(res["audio_b64"])
    assert len(wav_bytes) > 1000 and res["sample_rate"] == 44100, f"Bad output: {len(wav_bytes)}"
    print(f"[smoke] SEED-VC + HTDEMUCS + BIGVGAN + M4A E2E VERIFIED ({res['duration_sec']}s, {len(wav_bytes)} bytes)", flush=True)
PY

CMD ["python", "-u", "/app/handler.py"]
