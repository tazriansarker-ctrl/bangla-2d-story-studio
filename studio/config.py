"""Configuration, presets, and voice profiles for Bangla 2D Story Studio."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = BASE_DIR / "projects"
SHARED_AUDIO_DIR = BASE_DIR / "assets" / "audio"

# Default Google Drive parent folder ID for auto-uploads ("Bangla 2D animated video")
DEFAULT_DRIVE_FOLDER_ID = os.environ.get(
    "BANGLA_STUDIO_DRIVE_FOLDER_ID", "1BpCb3hNmsG0pWRJXD8UYO19nh6iQpZiF"
)

# Video 1 polished vertical defaults
DEFAULT_WIDTH = 720
DEFAULT_HEIGHT = 1280
DEFAULT_FPS = 30
MAX_EPISODE_SECONDS = 165.0  # 2:45 hard cap

# Exact Video 1 visual style prompt suffix for consistent AI chibi generation
VIDEO1_STYLE_BASE = (
    "Polished 2D chibi cartoon vector illustration, thick warm dark-brown outlines, "
    "cute rounded head proportions, expressive large glossy eyes with white highlights, "
    "soft cozy warm cel-shading and gentle gradients, storybook emotional warmth, "
    "clean crisp vector edges, zero text, no watermark, no speech bubbles."
)

# Free Edge TTS Bangladeshi & Bangla voice profiles with age/character modulation
# Uses bn-BD voices primarily and bn-IN voices + pitch/rate offsets for distinct roles.
VOICE_PROFILES: dict[str, dict[str, str]] = {
    "narrator_female": {
        "voice": "bn-BD-NabanitaNeural",
        "rate": "-4%",
        "pitch": "+0Hz",
        "description": "Warm, expressive Bangladeshi female narrator",
    },
    "narrator_male": {
        "voice": "bn-BD-PradeepNeural",
        "rate": "-4%",
        "pitch": "+0Hz",
        "description": "Warm, expressive Bangladeshi male narrator",
    },
    "young_woman": {
        "voice": "bn-BD-NabanitaNeural",
        "rate": "-2%",
        "pitch": "+3Hz",
        "description": "Young Bangladeshi village woman",
    },
    "elderly_mother": {
        "voice": "bn-IN-TanishaaNeural",
        "rate": "-12%",
        "pitch": "-8Hz",
        "description": "Gentle, frail elderly mother",
    },
    "sharp_bhabi": {
        "voice": "bn-IN-TanishaaNeural",
        "rate": "+6%",
        "pitch": "+8Hz",
        "description": "Sharp-tongued, haughty sister-in-law",
    },
    "stern_brother": {
        "voice": "bn-BD-PradeepNeural",
        "rate": "-6%",
        "pitch": "-7Hz",
        "description": "Deep, stern elder brother",
    },
    "elderly_father": {
        "voice": "bn-IN-BashkarNeural",
        "rate": "-10%",
        "pitch": "-10Hz",
        "description": "Deep, wise elderly father",
    },
    "young_man": {
        "voice": "bn-BD-PradeepNeural",
        "rate": "+0%",
        "pitch": "+3Hz",
        "description": "Young Bangladeshi man",
    },
    "child": {
        "voice": "bn-BD-NabanitaNeural",
        "rate": "+4%",
        "pitch": "+16Hz",
        "description": "Young child voice",
    },
}

# Video 1 subtitle box palette
SUBTITLE_STYLE = {
    "font_family": "Noto Sans Bengali",
    "font_size_720p": 32,
    "bg_rgba": (26, 20, 40, 0.92),
    "border_rgba": (255, 255, 255, 0.22),
    "text_rgba": (255, 255, 255, 1.0),
    "corner_radius": 18,
    "padding_x": 28,
    "padding_y": 18,
    "bottom_margin_ratio": 0.11,  # Keeps clear of Reels/Shorts UI overlay
    "max_width_ratio": 0.86,
}

# Available emotional BGM moods and SFX keys
BGM_MOODS = ("sad_piano", "nostalgic_village", "tense_drama", "cliffhanger_sting")
SFX_TYPES = ("rain", "night_crickets", "footsteps", "door_creak", "plate_clink", "whoosh", "heartbeat")
