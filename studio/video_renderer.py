"""High-speed 30fps hybrid 2D compositor & FFmpeg video renderer matching Video 1's vertical chibi polish."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy.io import wavfile

from .config import MAX_EPISODE_SECONDS, SUBTITLE_STYLE
from .music_sfx import ensure_audio_library
from .schema import EpisodeSpec, SceneSpec, SeriesSpec
from .subtitle_renderer import render_cliffhanger_card, render_prop_banner, render_subtitle_box
from .tts_engine import SynthesizedLine, synthesize_line


@dataclass
class PreparedScene:
    spec: SceneSpec
    lines: list[SynthesizedLine]
    duration: float
    start_time: float
    line_timings: list[tuple[float, float, SynthesizedLine]]  # scene-relative (start, end, line)


def _alpha_composite(dst_bgr: np.ndarray, src_rgba: np.ndarray, x: int, y: int, opacity: float = 1.0) -> None:
    """In-place fast RGBA over BGR compositing with bounds clipping."""
    if opacity <= 0.001:
        return
    dh, dw, _ = dst_bgr.shape
    sh, sw, _ = src_rgba.shape

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(dw, x + sw)
    y1 = min(dh, y + sh)
    if x0 >= x1 or y0 >= y1:
        return

    sx0 = x0 - x
    sy0 = y0 - y
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)

    patch = src_rgba[sy0:sy1, sx0:sx1]
    alpha = (patch[:, :, 3:4].astype(np.float32) / 255.0) * float(opacity)
    # src is RGB, dst is BGR
    src_bgr = patch[:, :, 2::-1].astype(np.float32)
    dst_slice = dst_bgr[y0:y1, x0:x1].astype(np.float32)
    dst_bgr[y0:y1, x0:x1] = np.clip(src_bgr * alpha + dst_slice * (1.0 - alpha), 0, 255).astype(np.uint8)


def _load_bg(path: Path, width: int, height: int, blur_radius: float, tint: str) -> np.ndarray:
    """Load background oversized by 12% for smooth Ken Burns pan/zoom, apply Video-1 soft blur & tint."""
    overscan_w = int(round(width * 1.12))
    overscan_h = int(round(height * 1.12))
    if path.exists():
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        # Aspect-fill crop
        ih, iw = img.shape[:2]
        scale = max(overscan_w / iw, overscan_h / ih)
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = (nw - overscan_w) // 2
        y0 = (nh - overscan_h) // 2
        bg = resized[y0 : y0 + overscan_h, x0 : x0 + overscan_w]
    else:
        # Warm cozy fallback gradient if background image isn't present
        bg = np.zeros((overscan_h, overscan_w, 3), dtype=np.uint8)
        for row in range(overscan_h):
            t = row / max(1, overscan_h - 1)
            bg[row, :, 0] = int(38 + 20 * (1 - t))   # B
            bg[row, :, 1] = int(46 + 38 * (1 - t))   # G
            bg[row, :, 2] = int(68 + 52 * (1 - t))   # R

    if blur_radius > 0.5:
        k = int(round(blur_radius * 2.5)) | 1
        bg = cv2.GaussianBlur(bg, (k, k), blur_radius)

    if tint == "warm_flashback":
        f = bg.astype(np.float32)
        f[:, :, 2] = np.clip(f[:, :, 2] * 1.14 + 14, 0, 255)
        f[:, :, 1] = np.clip(f[:, :, 1] * 1.03 + 6, 0, 255)
        f[:, :, 0] = np.clip(f[:, :, 0] * 0.80, 0, 255)
        bg = f.astype(np.uint8)
    elif tint == "night_blue":
        f = bg.astype(np.float32)
        f[:, :, 0] = np.clip(f[:, :, 0] * 1.08 + 10, 0, 255)
        f[:, :, 1] = np.clip(f[:, :, 1] * 0.78, 0, 255)
        f[:, :, 2] = np.clip(f[:, :, 2] * 0.68, 0, 255)
        bg = f.astype(np.uint8)
    elif tint == "rain_cool":
        f = bg.astype(np.float32)
        f[:, :, 0] = np.clip(f[:, :, 0] * 1.05 + 6, 0, 255)
        f[:, :, 1] = np.clip(f[:, :, 1] * 0.92, 0, 255)
        f[:, :, 2] = np.clip(f[:, :, 2] * 0.85, 0, 255)
        bg = f.astype(np.uint8)

    return bg


def _crop_ken_burns(bg_overscan: np.ndarray, width: int, height: int, progress: float, motion: str) -> np.ndarray:
    oh, ow = bg_overscan.shape[:2]
    # Smooth ease-in-out
    p = 0.5 - 0.5 * math.cos(math.pi * max(0.0, min(1.0, progress)))
    if motion == "zoom_in":
        scale = 1.0 + 0.08 * p
        cx, cy = ow / 2.0, oh / 2.0
    elif motion == "zoom_out":
        scale = 1.08 - 0.08 * p
        cx, cy = ow / 2.0, oh / 2.0
    elif motion == "pan_left":
        scale = 1.04
        cx = ow * (0.53 - 0.06 * p)
        cy = oh / 2.0
    elif motion == "pan_right":
        scale = 1.04
        cx = ow * (0.47 + 0.06 * p)
        cy = oh / 2.0
    else:
        scale = 1.02
        cx, cy = ow / 2.0, oh / 2.0

    cw = width / scale
    ch = height / scale
    x0 = int(round(max(0, min(ow - cw, cx - cw / 2.0))))
    y0 = int(round(max(0, min(oh - ch, cy - ch / 2.0))))
    x1 = int(round(min(ow, x0 + cw)))
    y1 = int(round(min(oh, y0 + ch)))
    crop = bg_overscan[y0:y1, x0:x1]
    return cv2.resize(crop, (width, height), interpolation=cv2.INTER_LINEAR)


def _apply_vignette(frame_bgr: np.ndarray, mask: np.ndarray) -> None:
    frame_bgr[:] = np.clip(frame_bgr.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _make_vignette_mask(width: int, height: int, strength: float = 0.34) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width / 2.0) / (width / 2.0)
    ny = (yy - height / 2.0) / (height / 2.0)
    r2 = nx * nx + ny * ny
    v = np.clip(1.0 - strength * np.maximum(0.0, r2 - 0.35), 0.55, 1.0)
    return v[:, :, None]


def _draw_ambient_effect(frame_bgr: np.ndarray, effect: str, t: float) -> None:
    h, w, _ = frame_bgr.shape
    if effect == "rain":
        # Crisp slanted animated monsoon rain streaks
        n_drops = 65
        for i in range(n_drops):
            seed = (i * 2654435761) & 0xFFFFFFFF
            rx = ((seed % w) + int(t * (180 + (seed % 90)))) % w
            ry = (((seed >> 8) % h) + int(t * (720 + (seed % 320)))) % h
            length = 22 + (seed % 20)
            cv2.line(frame_bgr, (rx, ry), (rx - 6, ry + length), (225, 220, 210), 1, cv2.LINE_AA)
    elif effect == "lantern_glow":
        # Warm pulsing kerosene kupi/lantern radial glow (fast downscaled blur)
        pulse = 0.88 + 0.12 * math.sin(t * 5.2) + 0.05 * math.sin(t * 11.7)
        sw, sh = max(32, w // 8), max(32, h // 8)
        small = np.zeros((sh, sw, 3), dtype=np.uint8)
        cx, cy = int(sw * 0.5), int(sh * 0.56)
        cv2.circle(small, (cx, cy), max(2, int(sw * 0.52 * pulse)), (45, 155, 255), -1)
        cv2.circle(small, (cx, cy), max(2, int(sw * 0.25 * pulse)), (95, 205, 255), -1)
        small = cv2.GaussianBlur(small, (0, 0), max(2.0, sw * 0.16))
        overlay = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(frame_bgr, 1.0, overlay, 0.28 * pulse, 0, frame_bgr)
    elif effect == "fog":
        sw, sh = max(32, w // 8), max(32, h // 8)
        small = np.zeros((sh, sw, 3), dtype=np.uint8)
        for band in range(3):
            by = int(sh * (0.58 + band * 0.13) + 1.5 * math.sin(t * 0.7 + band))
            bx = int((sw * 0.5) + 11 * math.sin(t * 0.35 + band * 2.1))
            cv2.ellipse(small, (bx, by), (int(sw * 0.75), max(2, int(sh * 0.09))), 0, 0, 360, (235, 232, 228), -1)
        small = cv2.GaussianBlur(small, (0, 0), 5.5)
        overlay = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(frame_bgr, 0.88, overlay, 0.22, 0, frame_bgr)
    elif effect == "fireflies":
        for i in range(18):
            seed = (i * 1103515245 + 12345) & 0xFFFFFFFF
            fx = int((seed % w) + 28 * math.sin(t * (0.8 + (i % 5) * 0.2) + i))
            fy = int(((seed >> 7) % int(h * 0.75)) + 22 * math.cos(t * 0.9 + i * 1.3))
            glow = 0.5 + 0.5 * math.sin(t * 3.1 + i * 1.7)
            if glow > 0.25:
                cv2.circle(frame_bgr, (fx % w, fy % h), int(3 + 3 * glow), (110, 235, 255), -1, cv2.LINE_AA)
    elif effect == "sepia_flashback":
        # Warm nostalgic border glow
        border = int(w * 0.03)
        cv2.rectangle(frame_bgr, (border, border), (w - border, h - border), (140, 185, 225), 2, cv2.LINE_AA)


def _draw_teardrops(frame_bgr: np.ndarray, cx: int, cy: int, scale: float, t: float) -> None:
    """Draw cute chibi glistening teardrop particles rolling down cheeks."""
    for side in (-1, 1):
        phase = (t * 0.75 + (0.0 if side == -1 else 0.45)) % 1.0
        tx = int(cx + side * 46 * scale)
        ty = int(cy - 45 * scale + phase * 82 * scale)
        r = max(3, int(6.5 * scale * (1.0 - 0.25 * phase)))
        # Translucent cyan-white chibi tear
        overlay = frame_bgr.copy()
        cv2.circle(overlay, (tx, ty), r, (255, 228, 175), -1, cv2.LINE_AA)
        cv2.circle(overlay, (tx - 1, ty - 2), max(1, r // 3), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.85 * (1.0 - 0.4 * phase), frame_bgr, 1.0 - 0.85 * (1.0 - 0.4 * phase), 0, frame_bgr)


def _load_rgba_sprite(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    img = Image.open(path).convert("RGBA")
    return np.array(img, dtype=np.uint8)


def _scale_rgba(rgba: np.ndarray, target_h: int) -> np.ndarray:
    sh, sw = rgba.shape[:2]
    if sh == target_h or sh <= 0:
        return rgba
    target_w = max(1, int(round(sw * (target_h / float(sh)))))
    return cv2.resize(rgba, (target_w, target_h), interpolation=cv2.INTER_AREA)


def _mix_episode_audio(
    prepared_scenes: list[PreparedScene],
    total_duration: float,
    audio_lib: dict[str, Path],
    out_wav: Path,
    sr: int = 44100,
) -> None:
    """Mix voiceover + crossfaded mood BGM (sidechain-ducked under speech) + scene SFX into stereo WAV."""
    n_samples = int(math.ceil(total_duration * sr))
    vo_track = np.zeros(n_samples, dtype=np.float32)
    bgm_track = np.zeros((n_samples, 2), dtype=np.float32)
    sfx_track = np.zeros((n_samples, 2), dtype=np.float32)

    # 1. Place voiceover lines accurately
    for psc in prepared_scenes:
        for rel_s, _rel_e, ln in psc.line_timings:
            abs_start = int(round((psc.start_time + rel_s) * sr))
            lsr, data = wavfile.read(str(ln.wav_path))
            mono = data.mean(axis=1).astype(np.float32) if data.ndim > 1 else data.astype(np.float32)
            mono /= 32768.0
            end = min(n_samples, abs_start + len(mono))
            if abs_start < n_samples and end > abs_start:
                vo_track[abs_start:end] += mono[: end - abs_start]

    # Normalize voiceover cleanly to ~ -2 dB peak
    vo_peak = float(np.max(np.abs(vo_track))) or 1.0
    vo_track = vo_track * (0.82 / vo_peak)

    # 2. Place scene mood BGM with smooth crossfades
    bgm_cache: dict[str, np.ndarray] = {}
    for psc in prepared_scenes:
        mood = psc.spec.mood
        key = f"bgm:{mood}"
        if key not in audio_lib:
            key = "bgm:sad_piano"
        if key not in bgm_cache:
            _, bdata = wavfile.read(str(audio_lib[key]))
            if bdata.ndim == 1:
                bdata = np.stack([bdata, bdata], axis=-1)
            bgm_cache[key] = bdata.astype(np.float32) / 32768.0

        loop = bgm_cache[key]
        s0 = int(round(psc.start_time * sr))
        s1 = min(n_samples, int(round((psc.start_time + psc.duration) * sr)))
        seg_len = max(0, s1 - s0)
        if seg_len == 0:
            continue
        # Tile loop to cover scene
        reps = int(math.ceil((s0 + seg_len) / float(len(loop)))) + 1
        tiled = np.tile(loop, (reps, 1))
        seg = tiled[s0 : s0 + seg_len].copy()
        fade = min(int(0.6 * sr), seg_len // 3)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        bgm_track[s0:s1] += seg

    # 3. Place subtle scene SFX
    for psc in prepared_scenes:
        s0 = int(round(psc.start_time * sr))
        s1 = min(n_samples, int(round((psc.start_time + psc.duration) * sr)))
        for sfx_name in psc.spec.sfx:
            key = f"sfx:{sfx_name}"
            if key not in audio_lib:
                continue
            _, sdata = wavfile.read(str(audio_lib[key]))
            if sdata.ndim == 1:
                sdata = np.stack([sdata, sdata], axis=-1)
            sarr = sdata.astype(np.float32) / 32768.0
            gain = 0.28 if sfx_name in ("rain", "night_crickets") else 0.42
            if sfx_name in ("rain", "night_crickets"):
                # Loop across the whole scene
                seg_len = max(0, s1 - s0)
                reps = int(math.ceil(seg_len / float(len(sarr)))) + 1
                seg = np.tile(sarr, (reps, 1))[:seg_len] * gain
                fade = min(int(0.4 * sr), seg_len // 3)
                if fade > 0:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
                    seg[:fade] *= ramp
                    seg[-fade:] *= ramp[::-1]
                sfx_track[s0:s1] += seg
            else:
                end = min(n_samples, s0 + len(sarr))
                if end > s0:
                    sfx_track[s0:end] += sarr[: end - s0] * gain

    # 4. Smooth sidechain ducking: lower BGM during active speech, swell warmly during pauses & outro
    win = int(0.18 * sr)
    vo_abs = np.abs(vo_track)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    speech_env = np.convolve(vo_abs, kernel, mode="same")
    speech_active = np.clip(speech_env * 14.0, 0.0, 1.0)
    # 0.16 during speech, 0.34 during emotional pauses & cliffhanger card
    bgm_gain = (0.34 - 0.18 * speech_active)[:, None]

    # Fade out final 1.2s smoothly
    out_fade = min(int(1.2 * sr), n_samples // 4)
    if out_fade > 0:
        bgm_gain[-out_fade:] *= np.linspace(1.0, 0.0, out_fade, dtype=np.float32)[:, None]

    stereo = np.stack([vo_track, vo_track], axis=-1) + bgm_track * bgm_gain + sfx_track
    peak = float(np.max(np.abs(stereo))) or 1.0
    if peak > 0.94:
        stereo = stereo * (0.92 / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_wav), sr, np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16))


def render_episode(
    series: SeriesSpec,
    episode: EpisodeSpec,
    project_dir: Path,
    output_path: Path | None = None,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
) -> Path:
    """Render a full 9:16 Bangla 2D animated episode MP4 with voice, music, SFX, puppet motion, and subtitles."""
    w = width or series.width
    h = height or series.height
    fps = fps or series.fps

    assets_dir = project_dir / "assets"
    cache_dir = project_dir / "cache" / f"part_{episode.part_number}"
    out_dir = project_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = out_dir / f"{series.slug}_part{episode.part_number}.mp4"

    # Build lookup tables
    char_map = {c.id: c for c in series.characters}
    bg_map = {b.id: b for b in series.backgrounds}
    prop_map = {p.id: p for p in series.props}

    # 1. Ensure BGM & SFX audio library
    audio_lib = ensure_audio_library()

    # 2. Synthesize every Bangla voiceover line via free Edge TTS
    prepared_scenes: list[PreparedScene] = []
    cursor = 0.0
    for sc in episode.scenes:
        syn_lines: list[SynthesizedLine] = []
        timings: list[tuple[float, float, SynthesizedLine]] = []
        sc_t = 0.22  # subtle lead-in breath per scene
        for ln in sc.lines:
            vp = ln.voice_profile
            if not vp:
                if ln.speaker == "narrator":
                    vp = series.narrator_voice_profile
                elif ln.speaker in char_map:
                    vp = char_map[ln.speaker].voice_profile
                else:
                    vp = series.narrator_voice_profile
            sl = synthesize_line(
                text_bn=ln.text_bn,
                speaker=ln.speaker,
                voice_profile_key=vp,
                emotion=ln.emotion,
                pause_after=ln.pause_after,
                cache_dir=cache_dir / "tts",
                fps=fps,
            )
            syn_lines.append(sl)
            timings.append((sc_t, sc_t + sl.duration, sl))
            sc_t += sl.duration + sl.pause_after
        sc_dur = max(1.8, sc_t + sc.hold_after)
        prepared_scenes.append(
            PreparedScene(
                spec=sc,
                lines=syn_lines,
                duration=sc_dur,
                start_time=cursor,
                line_timings=timings,
            )
        )
        cursor += sc_dur

    outro_dur = 3.6 if not episode.is_final_part else 2.2
    total_duration = cursor + outro_dur
    if total_duration > MAX_EPISODE_SECONDS:
        print(
            f"[warn] Episode {episode.part_number} duration is {total_duration:.1f}s "
            f"(target <= {MAX_EPISODE_SECONDS:.0f}s). Consider trimming 1-2 lines."
        )

    # 3. Mix full episode audio WAV
    mixed_wav = cache_dir / "episode_mix.wav"
    _mix_episode_audio(prepared_scenes, total_duration, audio_lib, mixed_wav)

    # 4. Preload backgrounds, character sprites, prop sprites, and subtitle boxes
    bg_cache: dict[tuple[str, float, str], np.ndarray] = {}
    sprite_cache: dict[str, np.ndarray | None] = {}
    subtitle_cache: dict[str, np.ndarray] = {}
    prop_banner_cache: dict[str, np.ndarray] = {}

    def get_char_sprite(cid: str, emo: str) -> np.ndarray | None:
        key = f"{cid}_{emo}"
        if key not in sprite_cache:
            p = assets_dir / "characters" / f"{cid}_{emo}.png"
            if not p.exists():
                p = assets_dir / "characters" / f"{cid}_neutral.png"
            sprite_cache[key] = _load_rgba_sprite(p)
        return sprite_cache[key]

    def get_prop_sprite(pid: str) -> np.ndarray | None:
        key = f"prop_{pid}"
        if key not in sprite_cache:
            p = assets_dir / "props" / f"{pid}.png"
            sprite_cache[key] = _load_rgba_sprite(p)
        return sprite_cache[key]

    for psc in prepared_scenes:
        sc = psc.spec
        bgs = bg_map.get(sc.background_id)
        blur = sc.blur_override if sc.blur_override is not None else (bgs.default_blur if bgs else 6.0)
        if sc.shot_type == "establishing":
            blur = min(blur, 1.5)
        tint = bgs.tint if bgs else "none"
        bkey = (sc.background_id, blur, tint)
        if bkey not in bg_cache:
            bg_cache[bkey] = _load_bg(assets_dir / "backgrounds" / f"{sc.background_id}.png", w, h, blur, tint)
        for ln in psc.lines:
            for _, _, ch_text in ln.subtitle_chunks:
                if ch_text not in subtitle_cache:
                    subtitle_cache[ch_text] = render_subtitle_box(ch_text, frame_width=w)

    cliffhanger_card = None
    if not episode.is_final_part:
        cliffhanger_card = render_cliffhanger_card(
            episode.part_number,
            episode.total_parts,
            cta_bn=episode.cliffhanger_cta_bn,
            frame_width=w,
            frame_height=h,
        )

    vignette = _make_vignette_mask(w, h, strength=0.32)

    # 5. Stream raw BGR24 frames straight into FFmpeg (fast & zero temp disk bloat!)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-i",
        str(mixed_wav),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    total_frames = int(math.ceil(total_duration * fps))
    crossfade_sec = 0.35

    def render_scene_frame(psc: PreparedScene, rel_t: float, abs_t: float) -> np.ndarray:
        sc = psc.spec
        bgs = bg_map.get(sc.background_id)
        blur = sc.blur_override if sc.blur_override is not None else (bgs.default_blur if bgs else 6.0)
        if sc.shot_type == "establishing":
            blur = min(blur, 1.5)
        tint = bgs.tint if bgs else "none"
        bg_os = bg_cache[(sc.background_id, blur, tint)]
        progress = min(1.0, max(0.0, rel_t / max(0.01, psc.duration)))
        frame = _crop_ken_burns(bg_os, w, h, progress, sc.camera_motion)

        # Find currently active speaking line & audio RMS energy
        active_speaker = ""
        active_emotion = "neutral"
        speech_energy = 0.0
        active_sub = ""
        sub_alpha = 1.0
        for ls, le, ln in psc.line_timings:
            if ls <= rel_t <= le:
                active_speaker = ln.speaker
                active_emotion = ln.emotion
                idx = min(len(ln.rms_envelope) - 1, max(0, int((rel_t - ls) * fps)))
                speech_energy = ln.rms_envelope[idx]
                l_rel = rel_t - ls
                for cs, ce, ctext in ln.subtitle_chunks:
                    if cs <= l_rel <= ce:
                        active_sub = ctext
                        fade_in = min(1.0, (l_rel - cs) / 0.14)
                        fade_out = min(1.0, (ce - l_rel) / 0.12)
                        sub_alpha = max(0.0, min(fade_in, fade_out))
                        break
                break

        # Draw Prop Cutaway OR Chibi Characters
        if sc.shot_type == "prop_cutaway" and sc.prop_id:
            prop_rgba = get_prop_sprite(sc.prop_id)
            if prop_rgba is not None:
                base_h = int(h * 0.46)
                float_scale = 1.0 + 0.03 * math.sin(rel_t * 1.4)
                scaled = _scale_rgba(prop_rgba, int(base_h * float_scale))
                # Gentle cozy tilt
                angle = 1.8 * math.sin(rel_t * 0.9)
                sh, sw = scaled.shape[:2]
                M = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, 1.0)
                rot = cv2.warpAffine(scaled, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
                px = (w - sw) // 2
                py = int(h * 0.22 + 8 * math.sin(rel_t * 1.8))
                _alpha_composite(frame, rot, px, py, opacity=min(1.0, rel_t / 0.25))

                # Optional crisp Bangla text badge floating neatly above prop
                prop_spec = prop_map.get(sc.prop_id)
                if prop_spec and prop_spec.overlay_text_bn:
                    if sc.prop_id not in prop_banner_cache:
                        prop_banner_cache[sc.prop_id] = render_prop_banner(
                            prop_spec.overlay_text_bn, width=int(w * 0.68), font_size=int(30 * (w / 720.0))
                        )
                    banner = prop_banner_cache[sc.prop_id]
                    bx = (w - banner.shape[1]) // 2
                    by = max(int(h * 0.11), int(py - banner.shape[0] - 10))
                    _alpha_composite(frame, banner, bx, by, opacity=min(1.0, rel_t / 0.35))
        elif sc.characters:
            n_chars = len(sc.characters)
            for idx_c, ch_entry in enumerate(sc.characters):
                cid = ch_entry["id"]
                emo = ch_entry.get("emotion", "neutral")
                is_speaking = (active_speaker == cid) or (active_speaker == "narrator" and n_chars == 1 and ch_entry.get("is_protagonist", False))
                if active_speaker == cid and active_emotion in ("sad", "crying", "angry", "shocked", "happy"):
                    emo = active_emotion

                # Use talking sprite on strong vocal syllables when available
                use_emo = emo
                if is_speaking and speech_energy > 0.28:
                    if (assets_dir / "characters" / f"{cid}_talking.png").exists() and emo in ("neutral", "talking"):
                        use_emo = "talking"

                sprite = get_char_sprite(cid, use_emo)
                if sprite is None:
                    continue

                pos = ch_entry.get("position", "center")
                c_scale = float(ch_entry.get("scale", 1.0))
                base_h = int(h * (0.64 if n_chars == 1 else 0.54) * c_scale)

                # Subtle puppet animation: breathing + speech energy micro-bounce
                breath = 1.0 + 0.008 * math.sin(abs_t * 2.4 + idx_c)
                talk_bounce = 1.0 + (0.018 * speech_energy if is_speaking else 0.0)
                cur_h = int(base_h * breath * talk_bounce)
                scaled = _scale_rgba(sprite, cur_h)

                # Slight tilt during emotional dialogue
                if is_speaking and speech_energy > 0.15:
                    tilt = 1.5 * math.sin(abs_t * 7.5) * speech_energy
                    sh, sw = scaled.shape[:2]
                    M = cv2.getRotationMatrix2D((sw / 2.0, sh * 0.85), tilt, 1.0)
                    scaled = cv2.warpAffine(scaled, M, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

                # Soft feather along the very bottom 24px so waist/knee crop never shows a hard floating line
                sh, sw = scaled.shape[:2]
                fade_rows = min(24, sh // 10)
                if fade_rows > 0:
                    scaled = scaled.copy()
                    ramp = np.linspace(1.0, 0.0, fade_rows, dtype=np.float32)[:, None]
                    scaled[-fade_rows:, :, 3] = (scaled[-fade_rows:, :, 3].astype(np.float32) * ramp).astype(np.uint8)

                if pos == "left":
                    cx = int(w * 0.30)
                elif pos == "right":
                    cx = int(w * 0.70)
                else:
                    cx = int(w * 0.50)

                # Anchor character base behind the lower-third subtitle card (exact Video 1 framing)
                enter_p = min(1.0, rel_t / 0.32)
                enter_ease = 1.0 - (1.0 - enter_p) ** 3
                y_bob = int(4 * math.sin(abs_t * 2.4 + idx_c) - (5 * speech_energy if is_speaking else 0))
                base_y = int(h * 0.89) - sh + y_bob + int((1.0 - enter_ease) * 26)
                px = cx - sw // 2

                # Dim non-speaking character slightly in two-shots so viewer focuses on speaker
                op = enter_ease
                if n_chars >= 2 and active_speaker and active_speaker != "narrator" and active_speaker != cid:
                    op *= 0.90

                _alpha_composite(frame, scaled, px, base_y, opacity=op)

                # Subtle animated falling teardrops when crying
                if ch_entry.get("crying", False) or (active_speaker == cid and active_emotion == "crying"):
                    _draw_teardrops(frame, cx, base_y + int(sh * 0.38), c_scale * 0.78 * (w / 720.0), abs_t)

        # Atmospheric effects + subtle warm vignette
        if sc.ambient_effect and sc.ambient_effect != "none":
            _draw_ambient_effect(frame, sc.ambient_effect, abs_t)
        _apply_vignette(frame, vignette)

        # Exact Video 1 dark rounded Bangla subtitle box at bottom safe zone
        if active_sub:
            sub_rgba = subtitle_cache[active_sub]
            sx = (w - sub_rgba.shape[1]) // 2
            sy = int(h * (1.0 - SUBTITLE_STYLE["bottom_margin_ratio"])) - sub_rgba.shape[0]
            _alpha_composite(frame, sub_rgba, sx, sy, opacity=sub_alpha)

        return frame

    # Render timeline frame-by-frame
    prev_scene_idx = 0
    for f_idx in range(total_frames):
        abs_t = f_idx / float(fps)

        if abs_t >= cursor:
            # Cliffhanger outro over frozen/slowly zooming final scene
            last_psc = prepared_scenes[-1]
            frame = render_scene_frame(last_psc, last_psc.duration - 0.01, abs_t)
            if cliffhanger_card is not None:
                o_t = abs_t - cursor
                op = min(1.0, o_t / 0.55)
                _alpha_composite(frame, cliffhanger_card, 0, 0, opacity=op)
            proc.stdin.write(frame.tobytes())
            continue

        # Locate active scene
        sc_idx = prev_scene_idx
        while sc_idx + 1 < len(prepared_scenes) and abs_t >= prepared_scenes[sc_idx + 1].start_time:
            sc_idx += 1
        prev_scene_idx = sc_idx
        psc = prepared_scenes[sc_idx]
        rel_t = abs_t - psc.start_time

        frame = render_scene_frame(psc, rel_t, abs_t)

        # Smooth crossfade transition from previous scene
        if sc_idx > 0 and rel_t < crossfade_sec:
            prev_psc = prepared_scenes[sc_idx - 1]
            prev_frame = render_scene_frame(prev_psc, prev_psc.duration - 0.01, abs_t)
            alpha = rel_t / crossfade_sec
            frame = cv2.addWeighted(frame, alpha, prev_frame, 1.0 - alpha, 0)

        proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"FFmpeg exited with code {ret}: {stderr_out[-400:]}")

    return output_path
