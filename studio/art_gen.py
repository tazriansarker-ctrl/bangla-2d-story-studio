"""Video 1 style chibi character, background & prop art generator + clean alpha matte extraction."""

from __future__ import annotations

import base64
import os
from collections import deque
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from .config import VIDEO1_STYLE_BASE
from .schema import SeriesSpec


def remove_solid_background_to_rgba(
    src_path: Path,
    dst_path: Path,
    tolerance: int = 38,
    feather: int = 1,
) -> Path:
    """
    Extract crisp RGBA sprite from a solid-color (white or green) background using border BFS flood-fill.
    Because it floods only from the outer image border, interior white eye highlights, teeth,
    and light-colored sarees/panjabis inside dark outlines are 100% preserved!
    """
    img = Image.open(src_path).convert("RGBA")
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape
    rgb = arr[:, :, :3].astype(np.int16)

    # Sample background color from the 4 corners
    corners = np.array(
        [
            rgb[2, 2],
            rgb[2, w - 3],
            rgb[h - 3, 2],
            rgb[h - 3, w - 3],
            rgb[2, w // 2],
            rgb[h - 3, w // 2],
        ],
        dtype=np.float32,
    )
    bg_color = np.median(corners, axis=0)

    # Compute Euclidean color distance from background color
    dist = np.sqrt(np.sum((rgb - bg_color) ** 2, axis=2))
    # Also check high-brightness near-white or bright chroma-green
    is_green_screen = (bg_color[1] > bg_color[0] + 40) and (bg_color[1] > bg_color[2] + 40)
    if is_green_screen:
        bg_candidate = (dist < tolerance * 2.1) | (
            (rgb[:, :, 1] > rgb[:, :, 0] + 35) & (rgb[:, :, 1] > rgb[:, :, 2] + 35)
        )
    else:
        bg_candidate = dist < tolerance

    # BFS flood-fill strictly from border pixels so inner eyes/clothes stay opaque
    visited = np.zeros((h, w), dtype=bool)
    bg_mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if bg_candidate[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if bg_candidate[y, x] and not visited[y, x]:
                visited[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        bg_mask[cy, cx] = True
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    alpha = np.where(bg_mask, 0, 255).astype(np.uint8)

    # Slight morphological erosion by 1px + gentle Gaussian anti-alias to eliminate bright fringe halos
    kernel = np.ones((3, 3), np.uint8)
    alpha = cv2.erode(alpha, kernel, iterations=1)
    if feather > 0:
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.7)

    # De-spill green tint on boundary pixels if green screen
    out_rgb = arr[:, :, :3].copy()
    if is_green_screen:
        edge = (alpha > 0) & (alpha < 250)
        g_excess = np.maximum(0, out_rgb[:, :, 1].astype(np.int16) - np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 2]).astype(np.int16))
        out_rgb[edge, 1] = np.clip(out_rgb[edge, 1].astype(np.int16) - g_excess[edge], 0, 255).astype(np.uint8)

    rgba = np.dstack([out_rgb, alpha])

    # Auto-crop transparent margins with a small 16px breathing pad
    ys, xs = np.where(alpha > 20)
    if len(ys) > 0 and len(xs) > 0:
        pad = 16
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(h, int(ys.max()) + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(w, int(xs.max()) + pad)
        rgba = rgba[y0:y1, x0:x1]

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(dst_path)
    return dst_path


def _call_gemini_image(
    prompt: str,
    out_path: Path,
    reference_image: Path | None = None,
    aspect_ratio: str = "9:16",
    model: str = "gemini-2.5-flash-image",
    api_key: str | None = None,
) -> Path:
    """Generate an image via Gemini native image generation API, with optional character reference conditioning."""
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Set GEMINI_API_KEY or place pre-generated PNGs in the project's assets/ directory."
        )

    parts: list[dict] = []
    if reference_image and reference_image.exists():
        b64 = base64.b64encode(reference_image.read_bytes()).decode("ascii")
        parts.append({"inlineData": {"mimeType": "image/png", "data": b64}})
        parts.append(
            {
                "text": (
                    "Keep the EXACT same character design, face shape, skin tone, hair, outfit colors, "
                    "and thick dark-brown chibi vector outline style as the reference image above. "
                    + prompt
                )
            }
        )
    else:
        parts.append({"text": prompt})

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }

    with httpx.Client(timeout=120) as client:
        r = client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json=payload,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Gemini image API error {r.status_code}: {r.text[:300]}")
        data = r.json()
        for part in data["candidates"][0]["content"]["parts"]:
            if "inlineData" in part:
                raw = base64.b64decode(part["inlineData"]["data"])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw)
                return out_path
    raise RuntimeError("No image bytes returned from Gemini image API.")


def generate_series_assets(
    series: SeriesSpec,
    project_dir: Path,
    overwrite: bool = False,
    model: str = "gemini-2.5-flash-image",
    api_key: str | None = None,
) -> dict[str, Path]:
    """Generate all missing backgrounds, character sprites (using ref sheets), and props for a series."""
    assets_dir = project_dir / "assets"
    bg_dir = assets_dir / "backgrounds"
    char_dir = assets_dir / "characters"
    prop_dir = assets_dir / "props"
    raw_dir = assets_dir / "raw"
    for d in (bg_dir, char_dir, prop_dir, raw_dir):
        d.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Path] = {}

    # 1. Backgrounds (9:16)
    for bg in series.backgrounds:
        out = bg_dir / f"{bg.id}.png"
        if overwrite or not out.exists():
            prompt = (
                f"{bg.prompt}. {VIDEO1_STYLE_BASE} "
                "Empty scenic background environment with NO people and NO characters, "
                "vertical 9:16 composition, cozy soft atmospheric lighting."
            )
            _call_gemini_image(prompt, out, aspect_ratio="9:16", model=model, api_key=api_key)
        manifest[f"bg:{bg.id}"] = out

    # 2. Characters (base neutral ref -> additional emotions conditioned on neutral ref!)
    for ch in series.characters:
        base_raw = raw_dir / f"{ch.id}_neutral.png"
        base_rgba = char_dir / f"{ch.id}_neutral.png"
        emotions = list(dict.fromkeys(["neutral"] + list(ch.emotions)))
        for emo in emotions:
            raw_p = raw_dir / f"{ch.id}_{emo}.png"
            rgba_p = char_dir / f"{ch.id}_{emo}.png"
            if overwrite or not rgba_p.exists():
                emo_desc = {
                    "neutral": "calm gentle expression, closed relaxed mouth, looking forward",
                    "sad": "deeply heartbroken sad expression, glistening watery eyes, upturned worried eyebrows, downcast mouth",
                    "crying": "crying expression with teary glistening eyes, trembling downturned mouth, heartbroken",
                    "shocked": "wide-eyed shocked amazed expression, raised eyebrows, small open 'O' mouth",
                    "angry": "stern furrowed angry eyebrows, sharp annoyed scowl, arms akimbo or pointing",
                    "talking": "expressive speaking pose, mouth open mid-sentence, gentle hand gesture",
                    "happy": "warm gentle loving smile, crinkled happy eyes",
                }.get(emo, emo)
                prompt = (
                    f"Single waist-up to three-quarter chibi character portrait of {ch.appearance_prompt}. "
                    f"Expression & pose: {emo_desc}. {VIDEO1_STYLE_BASE} "
                    "Centered on a completely flat, solid pure white (#FFFFFF) background with NO shadows, "
                    "NO floor, NO background scenery, clean crisp outer thick dark-brown contour."
                )
                ref = base_raw if (emo != "neutral" and base_raw.exists()) else None
                _call_gemini_image(
                    prompt, raw_p, reference_image=ref, aspect_ratio="3:4", model=model, api_key=api_key
                )
                remove_solid_background_to_rgba(raw_p, rgba_p)
            manifest[f"char:{ch.id}:{emo}"] = rgba_p

    # 3. Story Props (for Video 1 style cutaway close-ups)
    for prop in series.props:
        raw_p = raw_dir / f"prop_{prop.id}.png"
        rgba_p = prop_dir / f"{prop.id}.png"
        if overwrite or not rgba_p.exists():
            prompt = (
                f"Single centered 2D cartoon prop illustration: {prop.prompt}. {VIDEO1_STYLE_BASE} "
                "Centered on a completely flat solid pure white (#FFFFFF) background, no scenery, "
                "clean crisp thick dark-brown outline."
            )
            _call_gemini_image(prompt, raw_p, aspect_ratio="1:1", model=model, api_key=api_key)
            remove_solid_background_to_rgba(raw_p, rgba_p)
        manifest[f"prop:{prop.id}"] = rgba_p

    return manifest
