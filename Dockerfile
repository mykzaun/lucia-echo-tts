FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    HF_HUB_CACHE=/app/hf_cache/hub \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone Echo-TTS (pinned shallow clone) and install lightweight pure-Python deps (no torchcodec/gradio bloat)
RUN git clone --depth 1 https://github.com/jordandare/echo-tts.git /app/echo-tts \
    && pip install --no-cache-dir \
        huggingface-hub \
        hf_transfer \
        numpy \
        safetensors \
        einops \
        soundfile \
        runpod

# Patch Echo-TTS inference.py to use soundfile instead of torchcodec (zero FFmpeg/ABI issues)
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

# Bake Echo-TTS + Fish S1-DAC weights (~5.6 GB) into image for 5s FlashBoot cold starts and zero runtime downloads
RUN python - <<'PY'
from huggingface_hub import hf_hub_download
for repo, fname in [
    ("jordand/echo-tts-base", "pytorch_model.safetensors"),
    ("jordand/echo-tts-base", "pca_state.safetensors"),
    ("jordand/fish-s1-dac-min", "pytorch_model.safetensors"),
]:
    p = hf_hub_download(repo, fname)
    print(f"Cached {repo}/{fname} -> {p}", flush=True)
PY

ENV HF_HUB_OFFLINE=1

COPY handler.py /app/handler.py

CMD ["python", "-u", "/app/handler.py"]
