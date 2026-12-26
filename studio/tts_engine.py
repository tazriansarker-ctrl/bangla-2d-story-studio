"""Free Bangladeshi Bangla multi-voice TTS engine using Edge TTS + real-time speech envelope."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

import edge_tts
import numpy as np
from scipy.io import wavfile

from .config import VOICE_PROFILES
from .subtitle_renderer import split_bangla_chunks


@dataclass
class SynthesizedLine:
    wav_path: Path
    duration: float
    text_bn: str
    speaker: str
    emotion: str
    pause_after: float
    rms_envelope: list[float]  # 30Hz normalized speaking energy [0..1] for lip-sync
    subtitle_chunks: list[tuple[float, float, str]]  # (rel_start, rel_end, chunk_text)


def _trim_silence(wav_path: Path, threshold: float = 0.008, pad_sec: float = 0.05) -> None:
    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        mono = data.mean(axis=1)
    else:
        mono = data.astype(np.float32)
    peak = np.max(np.abs(mono)) or 1.0
    norm = np.abs(mono) / peak
    idx = np.where(norm > threshold)[0]
    if len(idx) == 0:
        return
    pad = int(pad_sec * sr)
    start = max(0, int(idx[0]) - pad)
    end = min(len(data), int(idx[-1]) + pad)
    wavfile.write(str(wav_path), sr, data[start:end])


def _extract_rms_envelope(wav_path: Path, fps: int = 30) -> tuple[float, list[float]]:
    sr, data = wavfile.read(str(wav_path))
    if data.ndim > 1:
        mono = data.mean(axis=1).astype(np.float32)
    else:
        mono = data.astype(np.float32)
    duration = len(mono) / float(sr)
    n_frames = max(1, int(np.ceil(duration * fps)))
    samples_per_frame = max(1, int(sr / fps))
    rms = []
    for i in range(n_frames):
        seg = mono[i * samples_per_frame : (i + 1) * samples_per_frame]
        if len(seg) == 0:
            rms.append(0.0)
        else:
            rms.append(float(np.sqrt(np.mean(seg * seg))))
    mx = max(rms) or 1.0
    norm = [min(1.0, v / (mx * 0.72)) for v in rms]
    return duration, norm


def _build_chunk_timings(text_bn: str, duration: float) -> list[tuple[float, float, str]]:
    chunks = split_bangla_chunks(text_bn, max_words=8)
    if not chunks:
        return []
    weights = [max(4, len(c.replace(" ", ""))) for c in chunks]
    total_w = float(sum(weights))
    out: list[tuple[float, float, str]] = []
    t = 0.0
    for c, w in zip(chunks, weights):
        dt = duration * (w / total_w)
        out.append((t, t + dt, c))
        t += dt
    if out:
        out[-1] = (out[-1][0], duration, out[-1][2])
    return out


async def _synthesize_edge_tts_async(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    mp3_path: Path,
) -> None:
    comm = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch)
    await comm.save(str(mp3_path))


def synthesize_line(
    text_bn: str,
    speaker: str,
    voice_profile_key: str,
    emotion: str,
    pause_after: float,
    cache_dir: Path,
    fps: int = 30,
) -> SynthesizedLine:
    """Synthesize one Bangla line via free Edge TTS with caching & WAV conversion."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    profile = VOICE_PROFILES.get(voice_profile_key, VOICE_PROFILES["narrator_female"])
    voice = profile["voice"]
    rate = profile["rate"]
    pitch = profile["pitch"]

    # Slight emotional pacing adjustments
    if emotion in ("sad", "crying") and rate == "-4%":
        rate = "-8%"
    elif emotion == "angry" and rate == "-4%":
        rate = "+3%"

    key_hash = hashlib.sha1(f"{voice}|{rate}|{pitch}|{text_bn}".encode("utf-8")).hexdigest()[:14]
    mp3_path = cache_dir / f"line_{key_hash}.mp3"
    wav_path = cache_dir / f"line_{key_hash}.wav"

    if not wav_path.exists() or wav_path.stat().st_size < 1000:
        asyncio.run(_synthesize_edge_tts_async(text_bn, voice, rate, pitch, mp3_path))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(mp3_path),
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _trim_silence(wav_path)

    duration, envelope = _extract_rms_envelope(wav_path, fps=fps)
    chunks = _build_chunk_timings(text_bn, duration)

    return SynthesizedLine(
        wav_path=wav_path,
        duration=duration,
        text_bn=text_bn,
        speaker=speaker,
        emotion=emotion,
        pause_after=pause_after,
        rms_envelope=envelope,
        subtitle_chunks=chunks,
    )
