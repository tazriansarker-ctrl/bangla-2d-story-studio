"""Gemini-powered 4-7 part regional Bangladeshi Bangla serialized script & storyboard generator."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .config import BGM_MOODS, SFX_TYPES, VOICE_PROFILES
from .schema import (
    BackgroundSpec,
    CharacterSpec,
    DialogueLine,
    EpisodeSpec,
    PropSpec,
    SceneSpec,
    SeriesSpec,
)

SYSTEM_PROMPT = f"""You are a master Bangladeshi emotional social-drama scriptwriter for viral 9:16 2D animated Reels/Shorts.
You write gripping 4-to-7-part serialized stories in natural, authentic RURAL BANGLADESHI BANGLA DIALECT
(e.g., কইরা, আছিলো, হইতো, আইছিলো, কইলো, আম্মা, আব্বা, মাইয়া, পোলা, হাইটা, যাইতে, থাইকা, আমাগো).

CRITICAL RULES:
1. Every episode MUST be <= 2 minutes 35 seconds when spoken (strictly 220 to 290 Bangla words per episode).
2. Episode 1 opens with an immediate 5-second emotional hook.
3. Every episode except the final part ends on a sharp emotional cliffhanger with CTA "পরের পর্ব দেখতে পেজটি ফলো করুন".
4. Output ONLY valid JSON matching the requested schema—no markdown fences, no commentary.
5. Keep characters reusable (3 to 5 characters total across the whole series) with clear Bangladeshi attire descriptions.
6. Available voice_profile values: {list(VOICE_PROFILES.keys())}.
7. Available mood values: {list(BGM_MOODS)}.
8. Available sfx values: {list(SFX_TYPES)}.
9. Available ambient_effect values: ["none", "rain", "lantern_glow", "fog", "sepia_flashback", "fireflies"].
10. Available shot_type values: ["character", "two_shot", "prop_cutaway", "establishing"].
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    return json.loads(text)


def generate_series_script(
    premise: str,
    num_parts: int = 5,
    slug: str | None = None,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> SeriesSpec:
    """Generate a complete serialized 4-7 part Bangladeshi Bangla story JSON via Gemini API."""
    num_parts = max(4, min(7, num_parts))
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set GEMINI_API_KEY in your environment to generate scripts with Gemini, "
            "or edit/import a series.json directly in the Web Studio UI."
        )

    user_prompt = f"""Create a {num_parts}-part serialized emotional Bangladeshi rural family drama based on this premise:
"{premise}"

Return a single JSON object with keys:
- slug (lowercase ascii snake_case)
- title_bn (compelling Bangla title)
- title_en (short English title)
- premise (1-2 sentence summary)
- narrator_voice_profile (e.g. "narrator_female" or "narrator_male")
- characters: list of {{id, name_bn, role, voice_profile, appearance_prompt, emotions}}
- backgrounds: list of {{id, name, prompt, default_blur, tint}} (4 to 6 reusable village backgrounds)
- props: list of {{id, name, prompt, overlay_text_bn}} (2 to 4 iconic emotional story props for close-up cutaways)
- episodes: list of {num_parts} episodes, each with:
  - part_number (1..{num_parts}), total_parts ({num_parts}), title_bn, hook_summary,
    cliffhanger_cta_bn, is_final_part (bool)
  - scenes: 6 to 9 scenes per episode, each with:
    - id, background_id, shot_type, characters (list of {{id, emotion, position ("left"|"center"|"right"), scale, crying}}),
      prop_id, camera_motion ("zoom_in"|"zoom_out"|"pan_left"|"pan_right"|"static"),
      mood, ambient_effect, sfx (list), hold_after (0.3-0.7),
      lines: list of {{speaker ("narrator" or char id), text_bn (regional Bangladeshi Bangla), emotion, pause_after (0.25-0.55)}}
"""

    # Try native Gemini REST API first (standard AI Studio key), fall back to OpenAI-compatible Bearer endpoint
    raw_text = ""
    with httpx.Client(timeout=120) as client:
        r = client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": user_prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.85},
            },
        )
        if r.status_code == 200:
            data = r.json()
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            r2 = client.post(
                "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.85,
                },
            )
            if r2.status_code != 200:
                raise RuntimeError(
                    f"Gemini API error (native={r.status_code}, openai-compat={r2.status_code}): {r2.text[:300]}"
                )
            raw_text = r2.json()["choices"][0]["message"]["content"]

    parsed = _extract_json(raw_text)
    if slug:
        parsed["slug"] = slug

    # Deserialize cleanly through SeriesSpec
    tmp = SeriesSpec(
        slug=parsed["slug"],
        title_bn=parsed["title_bn"],
        title_en=parsed.get("title_en", parsed["slug"]),
        premise=parsed.get("premise", premise),
        narrator_voice_profile=parsed.get("narrator_voice_profile", "narrator_female"),
        characters=[CharacterSpec(**c) for c in parsed.get("characters", [])],
        backgrounds=[BackgroundSpec(**b) for b in parsed.get("backgrounds", [])],
        props=[PropSpec(**p) for p in parsed.get("props", [])],
        episodes=[
            EpisodeSpec(
                part_number=ep["part_number"],
                total_parts=ep.get("total_parts", num_parts),
                title_bn=ep.get("title_bn", f"পর্ব {ep['part_number']}"),
                hook_summary=ep.get("hook_summary", ""),
                cliffhanger_cta_bn=ep.get("cliffhanger_cta_bn", "পরের পর্ব দেখতে পেজটি ফলো করুন"),
                is_final_part=bool(ep.get("is_final_part", ep["part_number"] == num_parts)),
                scenes=[
                    SceneSpec(
                        id=sc["id"],
                        background_id=sc["background_id"],
                        shot_type=sc.get("shot_type", "character"),
                        characters=sc.get("characters", []),
                        prop_id=sc.get("prop_id", ""),
                        camera_motion=sc.get("camera_motion", "zoom_in"),
                        mood=sc.get("mood", "sad_piano"),
                        ambient_effect=sc.get("ambient_effect", "none"),
                        sfx=sc.get("sfx", []),
                        hold_after=float(sc.get("hold_after", 0.35)),
                        lines=[DialogueLine(**ln) for ln in sc.get("lines", [])],
                    )
                    for sc in ep.get("scenes", [])
                ],
            )
            for ep in parsed.get("episodes", [])
        ],
    )
    return tmp
