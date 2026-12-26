"""Structured schema for serialized Bangla 2D animated story series."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class CharacterSpec:
    id: str
    name_bn: str
    role: str
    voice_profile: str = "young_woman"
    appearance_prompt: str = ""
    emotions: list[str] = field(default_factory=lambda: ["neutral", "sad", "talking"])


@dataclass
class BackgroundSpec:
    id: str
    name: str
    prompt: str
    default_blur: float = 7.0
    tint: str = "none"  # none | warm_flashback | night_blue | rain_cool


@dataclass
class PropSpec:
    id: str
    name: str
    prompt: str
    overlay_text_bn: str = ""  # Optional crisp PangoCairo Bangla text stamped onto prop


@dataclass
class DialogueLine:
    speaker: str  # "narrator" or character id
    text_bn: str
    voice_profile: str = ""  # overrides character voice_profile if set
    emotion: str = "neutral"  # neutral | sad | crying | shocked | angry | happy | talking
    pause_after: float = 0.35


@dataclass
class SceneSpec:
    id: str
    background_id: str
    shot_type: str = "character"  # character | two_shot | prop_cutaway | establishing
    characters: list[dict[str, Any]] = field(default_factory=list)
    # Example character entry:
    # {"id": "rahima", "emotion": "sad", "position": "center", "scale": 1.0, "crying": True}
    prop_id: str = ""
    camera_motion: str = "zoom_in"  # zoom_in | zoom_out | pan_left | pan_right | static
    blur_override: float | None = None
    mood: str = "sad_piano"  # sad_piano | nostalgic_village | tense_drama | cliffhanger_sting
    ambient_effect: str = "none"  # none | rain | lantern_glow | fog | sepia_flashback | fireflies
    sfx: list[str] = field(default_factory=list)
    lines: list[DialogueLine] = field(default_factory=list)
    hold_after: float = 0.35


@dataclass
class EpisodeSpec:
    part_number: int
    total_parts: int
    title_bn: str
    hook_summary: str = ""
    cliffhanger_cta_bn: str = "পরের পর্ব দেখতে পেজটি ফলো করুন"
    is_final_part: bool = False
    scenes: list[SceneSpec] = field(default_factory=list)


@dataclass
class SeriesSpec:
    slug: str
    title_bn: str
    title_en: str
    premise: str
    dialect_note: str = "Rural Bangladeshi Bangla (কইরা, আছিলো, হইতো, আম্মা/আব্বা)"
    narrator_voice_profile: str = "narrator_female"
    width: int = 720
    height: int = 1280
    fps: int = 30
    characters: list[CharacterSpec] = field(default_factory=list)
    backgrounds: list[BackgroundSpec] = field(default_factory=list)
    props: list[PropSpec] = field(default_factory=list)
    episodes: list[EpisodeSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SeriesSpec":
        raw = json.loads(path.read_text(encoding="utf-8"))
        characters = [CharacterSpec(**c) for c in raw.get("characters", [])]
        backgrounds = [BackgroundSpec(**b) for b in raw.get("backgrounds", [])]
        props = [PropSpec(**p) for p in raw.get("props", [])]
        episodes = []
        for ep in raw.get("episodes", []):
            scenes = []
            for sc in ep.get("scenes", []):
                lines = [DialogueLine(**ln) for ln in sc.get("lines", [])]
                sc_copy = dict(sc)
                sc_copy["lines"] = lines
                scenes.append(SceneSpec(**sc_copy))
            ep_copy = dict(ep)
            ep_copy["scenes"] = scenes
            episodes.append(EpisodeSpec(**ep_copy))
        return cls(
            slug=raw["slug"],
            title_bn=raw["title_bn"],
            title_en=raw.get("title_en", raw["slug"]),
            premise=raw.get("premise", ""),
            dialect_note=raw.get("dialect_note", ""),
            narrator_voice_profile=raw.get("narrator_voice_profile", "narrator_female"),
            width=raw.get("width", 720),
            height=raw.get("height", 1280),
            fps=raw.get("fps", 30),
            characters=characters,
            backgrounds=backgrounds,
            props=props,
            episodes=episodes,
        )
