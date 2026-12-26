"""Royalty-free emotional piano/strings BGM generator (via FluidSynth) + procedural rural SFX."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
from midiutil import MIDIFile
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

from .config import SHARED_AUDIO_DIR

SOUNDFONT_PATH = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")


def _write_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = np.max(np.abs(samples)) or 1.0
    if peak > 0.95:
        samples = samples * (0.92 / peak)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def _render_midi_to_wav(midi_path: Path, wav_path: Path, sr: int = 44100) -> None:
    if shutil.which("fluidsynth") and SOUNDFONT_PATH.exists():
        subprocess.run(
            [
                "fluidsynth",
                "-ni",
                "-q",
                "-F",
                str(wav_path),
                "-r",
                str(sr),
                "-g",
                "0.75",
                str(SOUNDFONT_PATH),
                str(midi_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    else:
        # Fallback clean warm harmonic pad if FluidSynth isn't installed
        dur = 32.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = 0.15 * np.sin(2 * np.pi * 220 * t) + 0.08 * np.sin(2 * np.pi * 329.6 * t)
        _write_wav(wav_path, sig, sr)


def _compose_sad_piano(midi_path: Path) -> None:
    """Gentle A-minor emotional piano arpeggios + warm cello/strings."""
    mf = MIDIFile(4, deinterleave=False)
    tempo = 64
    for tr in range(4):
        mf.addTempo(tr, 0, tempo)
    mf.addProgramChange(0, 0, 0, 0)   # Acoustic Grand Piano (arpeggio)
    mf.addProgramChange(1, 1, 0, 48)  # String Ensemble 1
    mf.addProgramChange(2, 2, 0, 42)  # Cello
    mf.addProgramChange(3, 3, 0, 0)   # Acoustic Grand Piano (upper melody)

    # Progression: Am - F - C - G | Dm - Am - E7 - Am (repeated twice)
    chords = [
        (45, [57, 60, 64, 69]),
        (41, [53, 57, 60, 65]),
        (48, [55, 60, 64, 67]),
        (43, [55, 59, 62, 67]),
        (50, [57, 62, 65, 69]),
        (45, [57, 60, 64, 69]),
        (40, [56, 59, 64, 68]),
        (45, [57, 60, 64, 69]),
    ] * 2

    melody = [
        72, 71, 69, 64,  65, 64, 60, 57,
        64, 67, 69, 67,  64, 62, 59, 62,
        65, 69, 72, 69,  64, 67, 64, 60,
        64, 62, 59, 56,  57, 60, 64, 69,
    ]

    beat = 0.0
    for idx, (bass, notes) in enumerate(chords):
        # Warm cello bass
        mf.addNote(2, 2, bass, beat, 3.8, 54)
        # Soft strings pad
        for n in notes[:3]:
            mf.addNote(1, 1, n, beat, 3.8, 40)
        # Expressive broken piano arpeggio
        pattern = [notes[0], notes[1], notes[2], notes[3], notes[2], notes[1], notes[2], notes[0]]
        for step, n in enumerate(pattern):
            vel = 52 + (step % 3) * 4
            mf.addNote(0, 0, n, beat + step * 0.5, 0.45, vel)
        # Sparse upper melody notes on separate track
        m1 = melody[(idx * 2) % len(melody)]
        m2 = melody[(idx * 2 + 1) % len(melody)]
        mf.addNote(3, 3, m1, beat + 0.5, 1.7, 62)
        mf.addNote(3, 3, m2, beat + 2.5, 1.4, 58)
        beat += 4.0

    with open(midi_path, "wb") as f:
        mf.writeFile(f)


def _compose_nostalgic_village(midi_path: Path) -> None:
    """Warm D-minor/F-major nostalgic rural storytelling piano + acoustic guitar + flute."""
    mf = MIDIFile(3, deinterleave=False)
    tempo = 70
    for tr in range(3):
        mf.addTempo(tr, 0, tempo)
    mf.addProgramChange(0, 0, 0, 24)  # Nylon Acoustic Guitar
    mf.addProgramChange(1, 1, 0, 0)   # Piano
    mf.addProgramChange(2, 2, 0, 73)  # Flute (Bansuri-like warmth)

    chords = [
        (50, [62, 65, 69, 74]),
        (46, [58, 62, 65, 70]),
        (41, [57, 60, 65, 69]),
        (48, [55, 60, 64, 67]),
    ] * 4

    flute_notes = [74, 72, 69, 65, 67, 69, 70, 69, 65, 64, 62, 65, 69, 67, 64, 62]
    beat = 0.0
    for idx, (bass, notes) in enumerate(chords):
        mf.addNote(1, 1, bass, beat, 3.8, 48)
        for step in range(4):
            mf.addNote(0, 0, notes[step % len(notes)], beat + step * 1.0, 0.9, 50)
        if idx % 2 == 0:
            mf.addNote(2, 2, flute_notes[idx % len(flute_notes)], beat + 0.5, 2.8, 56)
        beat += 4.0

    with open(midi_path, "wb") as f:
        mf.writeFile(f)


def _compose_tense_drama(midi_path: Path) -> None:
    """E-minor brooding low strings + sparse tense piano."""
    mf = MIDIFile(2, deinterleave=False)
    tempo = 68
    mf.addTempo(0, 0, tempo)
    mf.addTempo(1, 0, tempo)
    mf.addProgramChange(0, 0, 0, 48)  # Strings
    mf.addProgramChange(1, 1, 0, 0)   # Piano

    chords = [
        (40, [52, 55, 59]),
        (40, [52, 55, 60]),
        (36, [48, 52, 55]),
        (35, [47, 51, 54]),
    ] * 4
    beat = 0.0
    for bass, notes in chords:
        mf.addNote(0, 0, bass, beat, 3.8, 62)
        for n in notes:
            mf.addNote(0, 0, n, beat, 3.8, 46)
        mf.addNote(1, 1, notes[0] + 12, beat, 1.5, 56)
        mf.addNote(1, 1, notes[2] + 12, beat + 2.0, 1.5, 52)
        beat += 4.0

    with open(midi_path, "wb") as f:
        mf.writeFile(f)


def _compose_cliffhanger_sting(midi_path: Path) -> None:
    """Dramatic emotional reveal / cliffhanger swell."""
    mf = MIDIFile(2, deinterleave=False)
    mf.addTempo(0, 0, 62)
    mf.addTempo(1, 0, 62)
    mf.addProgramChange(0, 0, 0, 48)  # Strings
    mf.addProgramChange(1, 1, 0, 0)   # Piano

    # Rising tension into resonant minor chord
    for i, bass in enumerate([45, 43, 41, 40, 45]):
        t = i * 4.0
        mf.addNote(1, 1, bass, t, 3.8, 72)
        mf.addNote(1, 1, bass + 12, t, 3.8, 66)
        for n in [bass + 12, bass + 15, bass + 19]:
            mf.addNote(0, 0, n, t, 3.8, 68)
        mf.addNote(1, 1, bass + 24, t + 1.5, 2.2, 64)

    with open(midi_path, "wb") as f:
        mf.writeFile(f)


def _generate_sfx(sfx_dir: Path, sr: int = 44100) -> None:
    """Generate clean, realistic subtle SFX WAVs for Bangladeshi rural stories."""
    rng = np.random.default_rng(42)

    # 1. Soft monsoon rain loop (12s)
    rain_path = sfx_dir / "rain.wav"
    if not rain_path.exists():
        dur = 12.0
        n = int(sr * dur)
        white = rng.normal(0, 1, n)
        b, a = butter(3, [400 / (sr / 2), 4500 / (sr / 2)], btype="band")
        rain = filtfilt(b, a, white) * 0.14
        # Add subtle random droplet clicks
        for _ in range(90):
            pos = int(rng.integers(0, n - 400))
            t = np.arange(400) / sr
            freq = float(rng.uniform(1100, 2600))
            rain[pos : pos + 400] += 0.08 * np.sin(2 * np.pi * freq * t) * np.exp(-t * 90)
        _write_wav(rain_path, rain, sr)

    # 2. Rural night crickets (10s)
    crickets_path = sfx_dir / "night_crickets.wav"
    if not crickets_path.exists():
        dur = 10.0
        n = int(sr * dur)
        t = np.arange(n) / sr
        carrier = np.sin(2 * np.pi * 4300 * t) + 0.4 * np.sin(2 * np.pi * 8600 * t)
        pulse = (np.sin(2 * np.pi * 38 * t) > 0.2).astype(np.float32)
        chirp_env = np.maximum(0.0, np.sin(2 * np.pi * 0.85 * t)) ** 4
        sig = carrier * pulse * chirp_env * 0.07
        _write_wav(crickets_path, sig, sr)

    # 3. Soft courtyard footsteps (2.5s)
    foot_path = sfx_dir / "footsteps.wav"
    if not foot_path.exists():
        dur = 2.5
        n = int(sr * dur)
        sig = np.zeros(n, dtype=np.float32)
        b, a = butter(2, 600 / (sr / 2), btype="low")
        for step_t in (0.2, 0.8, 1.4, 2.0):
            idx = int(step_t * sr)
            burst = filtfilt(b, a, rng.normal(0, 1, int(0.15 * sr)))
            env = np.exp(-np.linspace(0, 6, len(burst)))
            sig[idx : idx + len(burst)] += burst * env * 0.35
        _write_wav(foot_path, sig, sr)

    # 4. Old metal box / wooden door creak (1.6s)
    creak_path = sfx_dir / "door_creak.wav"
    if not creak_path.exists():
        dur = 1.6
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        freq = 280 + 180 * np.sin(2 * np.pi * 0.9 * t) + 60 * np.sin(2 * np.pi * 17 * t)
        phase = 2 * np.pi * np.cumsum(freq) / sr
        env = np.sin(np.pi * t / dur) ** 1.5
        sig = (0.35 * np.sin(phase) + 0.18 * np.sin(2.02 * phase) + 0.1 * np.sin(3.1 * phase)) * env * 0.28
        _write_wav(creak_path, sig, sr)

    # 5. Metallic tin clink / latch (1.0s)
    clink_path = sfx_dir / "plate_clink.wav"
    if not clink_path.exists():
        dur = 1.0
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        sig = (
            0.4 * np.sin(2 * np.pi * 1480 * t) * np.exp(-t * 14)
            + 0.3 * np.sin(2 * np.pi * 2390 * t) * np.exp(-t * 19)
            + 0.2 * np.sin(2 * np.pi * 3710 * t) * np.exp(-t * 25)
        ) * 0.32
        _write_wav(clink_path, sig, sr)

    # 6. Soft scene whoosh (0.7s)
    whoosh_path = sfx_dir / "whoosh.wav"
    if not whoosh_path.exists():
        dur = 0.7
        n = int(sr * dur)
        white = rng.normal(0, 1, n)
        b, a = butter(2, [200 / (sr / 2), 1400 / (sr / 2)], btype="band")
        sig = filtfilt(b, a, white) * (np.sin(np.pi * np.linspace(0, 1, n)) ** 2) * 0.22
        _write_wav(whoosh_path, sig, sr)

    # 7. Dramatic heartbeat (2.2s)
    hb_path = sfx_dir / "heartbeat.wav"
    if not hb_path.exists():
        dur = 2.2
        n = int(sr * dur)
        sig = np.zeros(n, dtype=np.float32)
        for beat_t in (0.15, 0.38, 1.15, 1.38):
            idx = int(beat_t * sr)
            bt = np.linspace(0, 0.18, int(0.18 * sr), endpoint=False)
            thump = np.sin(2 * np.pi * (62 - 22 * bt / 0.18) * bt) * np.exp(-bt * 18)
            sig[idx : idx + len(thump)] += thump * 0.65
        _write_wav(hb_path, sig, sr)


def ensure_audio_library(audio_root: Path = SHARED_AUDIO_DIR) -> dict[str, Path]:
    """Generate and cache all BGM mood tracks and SFX clips."""
    bgm_dir = audio_root / "bgm"
    sfx_dir = audio_root / "sfx"
    midi_dir = audio_root / "midi"
    bgm_dir.mkdir(parents=True, exist_ok=True)
    sfx_dir.mkdir(parents=True, exist_ok=True)
    midi_dir.mkdir(parents=True, exist_ok=True)

    composers = {
        "sad_piano": _compose_sad_piano,
        "nostalgic_village": _compose_nostalgic_village,
        "tense_drama": _compose_tense_drama,
        "cliffhanger_sting": _compose_cliffhanger_sting,
    }
    paths: dict[str, Path] = {}
    for mood, fn in composers.items():
        wav_path = bgm_dir / f"{mood}.wav"
        midi_path = midi_dir / f"{mood}.mid"
        if not wav_path.exists() or wav_path.stat().st_size < 10000:
            fn(midi_path)
            _render_midi_to_wav(midi_path, wav_path)
        paths[f"bgm:{mood}"] = wav_path

    _generate_sfx(sfx_dir)
    for p in sfx_dir.glob("*.wav"):
        paths[f"sfx:{p.stem}"] = p
    return paths
