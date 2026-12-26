"""Pixel-perfect Bangla text, Video-1 dark rounded subtitle box, and cliffhanger CTA renderer using PangoCairo + HarfBuzz."""

from __future__ import annotations

import math
import sys
from pathlib import Path

for _dist in ("/usr/lib/python3/dist-packages", "/usr/local/lib/python3/dist-packages"):
    if Path(_dist).exists() and _dist not in sys.path:
        sys.path.append(_dist)

import cairo
import gi
import numpy as np

gi.require_version("Pango", "1.0")
gi.require_version("PangoCairo", "1.0")
from gi.repository import Pango, PangoCairo  # noqa: E402

from .config import SUBTITLE_STYLE


def _rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def _surface_to_rgba(surface: cairo.ImageSurface) -> np.ndarray:
    """Convert ARGB32 premultiplied Cairo surface to straight RGBA uint8 array."""
    w, h = surface.get_width(), surface.get_height()
    buf = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape((h, w, 4)).copy()
    # Cairo ARGB32 on little-endian is BGRA in memory
    b = buf[:, :, 0].astype(np.float32)
    g = buf[:, :, 1].astype(np.float32)
    r = buf[:, :, 2].astype(np.float32)
    a = buf[:, :, 3].astype(np.float32)
    mask = a > 0
    r[mask] = np.clip(r[mask] * 255.0 / a[mask], 0, 255)
    g[mask] = np.clip(g[mask] * 255.0 / a[mask], 0, 255)
    b[mask] = np.clip(b[mask] * 255.0 / a[mask], 0, 255)
    out = np.stack([r, g, b, a], axis=-1).astype(np.uint8)
    return out


def split_bangla_chunks(text: str, max_words: int = 8) -> list[str]:
    """Split a Bangla sentence into concise 1–2 line subtitle chunks."""
    text = " ".join(text.strip().split())
    if not text:
        return []
    # Prefer natural clause breaks first
    clauses: list[str] = []
    cur = ""
    for ch in text:
        cur += ch
        if ch in ("।", "?", "!", ","):
            if cur.strip():
                clauses.append(cur.strip())
            cur = ""
    if cur.strip():
        clauses.append(cur.strip())

    chunks: list[str] = []
    buf: list[str] = []
    for clause in clauses:
        words = clause.split()
        if len(buf) + len(words) <= max_words:
            buf.extend(words)
        else:
            if buf:
                chunks.append(" ".join(buf))
                buf = []
            while len(words) > max_words:
                chunks.append(" ".join(words[:max_words]))
                words = words[max_words:]
            buf = words
    if buf:
        chunks.append(" ".join(buf))
    return chunks


def render_subtitle_box(
    text_bn: str,
    frame_width: int = 720,
    font_scale: float | None = None,
) -> np.ndarray:
    """Render Video 1's exact dark rounded Bangla subtitle box as RGBA numpy array."""
    scale = font_scale if font_scale is not None else (frame_width / 720.0)
    font_size = int(round(SUBTITLE_STYLE["font_size_720p"] * scale))
    pad_x = int(round(SUBTITLE_STYLE["padding_x"] * scale))
    pad_y = int(round(SUBTITLE_STYLE["padding_y"] * scale))
    radius = int(round(SUBTITLE_STYLE["corner_radius"] * scale))
    max_box_w = int(round(frame_width * SUBTITLE_STYLE["max_width_ratio"]))
    max_text_w = max_box_w - 2 * pad_x

    # Measure text first
    tmp_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    tmp_ctx = cairo.Context(tmp_surf)
    layout = PangoCairo.create_layout(tmp_ctx)
    desc = Pango.FontDescription(f"{SUBTITLE_STYLE['font_family']} Bold {font_size}px")
    layout.set_font_description(desc)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_width(max_text_w * Pango.SCALE)
    layout.set_line_spacing(1.22)
    layout.set_text(text_bn, -1)

    _, logical = layout.get_pixel_extents()
    text_w = max(logical.width, int(180 * scale))
    text_h = max(logical.height, int(38 * scale))

    box_w = min(max_box_w, text_w + 2 * pad_x)
    box_h = text_h + 2 * pad_y
    shadow_pad = int(round(12 * scale))
    surf_w = box_w + 2 * shadow_pad
    surf_h = box_h + 2 * shadow_pad

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, surf_w, surf_h)
    ctx = cairo.Context(surface)

    # Soft drop shadow
    for i, alpha in ((4, 0.14), (2, 0.22)):
        _rounded_rect(
            ctx,
            shadow_pad,
            shadow_pad + i * scale,
            box_w,
            box_h,
            radius,
        )
        ctx.set_source_rgba(0.03, 0.01, 0.08, alpha)
        ctx.fill()

    # Main dark plum-charcoal box (exact Video 1 look)
    bg_r, bg_g, bg_b, bg_a = SUBTITLE_STYLE["bg_rgba"]
    _rounded_rect(ctx, shadow_pad, shadow_pad, box_w, box_h, radius)
    ctx.set_source_rgba(bg_r / 255.0, bg_g / 255.0, bg_b / 255.0, bg_a)
    ctx.fill_preserve()

    # Subtle light border
    br_r, br_g, br_b, br_a = SUBTITLE_STYLE["border_rgba"]
    ctx.set_source_rgba(br_r / 255.0, br_g / 255.0, br_b / 255.0, br_a)
    ctx.set_line_width(max(1.5, 2.0 * scale))
    ctx.stroke()

    # Draw Bangla text centered inside box
    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(desc)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_width((box_w - 2 * pad_x) * Pango.SCALE)
    layout.set_line_spacing(1.22)
    layout.set_text(text_bn, -1)

    _, l2 = layout.get_pixel_extents()
    tx = shadow_pad + pad_x
    ty = shadow_pad + (box_h - l2.height) / 2.0 - l2.y

    # Subtle dark text shadow for crispness
    ctx.save()
    ctx.move_to(tx, ty + 1.5 * scale)
    ctx.set_source_rgba(0, 0, 0, 0.45)
    PangoCairo.show_layout(ctx, layout)
    ctx.restore()

    ctx.move_to(tx, ty)
    tr, tg, tb, ta = SUBTITLE_STYLE["text_rgba"]
    ctx.set_source_rgba(tr / 255.0, tg / 255.0, tb / 255.0, ta)
    PangoCairo.show_layout(ctx, layout)

    return _surface_to_rgba(surface)


def render_cliffhanger_card(
    part_number: int,
    total_parts: int,
    cta_bn: str = "পরের পর্ব দেখতে পেজটি ফলো করুন",
    frame_width: int = 720,
    frame_height: int = 1280,
) -> np.ndarray:
    """Render an emotional cliffhanger outro overlay card in crisp Bangla."""
    scale = frame_width / 720.0
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, frame_width, frame_height)
    ctx = cairo.Context(surface)

    # Warm dark scrim
    ctx.set_source_rgba(0.06, 0.04, 0.10, 0.68)
    ctx.rectangle(0, 0, frame_width, frame_height)
    ctx.fill()

    card_w = int(frame_width * 0.84)
    card_h = int(310 * scale)
    card_x = (frame_width - card_w) / 2.0
    card_y = (frame_height - card_h) / 2.0

    # Card background
    _rounded_rect(ctx, card_x, card_y, card_w, card_h, 28 * scale)
    ctx.set_source_rgba(0.11, 0.08, 0.17, 0.95)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.96, 0.75, 0.36, 0.85)
    ctx.set_line_width(3.0 * scale)
    ctx.stroke()

    # Top pill: "পর্ব ১ সমাপ্ত"
    bn_digits = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
    part_bn = f"পর্ব {str(part_number).translate(bn_digits)} / {str(total_parts).translate(bn_digits)}"

    pill_w = int(210 * scale)
    pill_h = int(46 * scale)
    pill_x = (frame_width - pill_w) / 2.0
    pill_y = card_y - pill_h / 2.0
    _rounded_rect(ctx, pill_x, pill_y, pill_w, pill_h, 23 * scale)
    ctx.set_source_rgba(0.88, 0.56, 0.18, 1.0)
    ctx.fill()

    def draw_centered(text: str, font_str: str, y_center: float, rgba: tuple[float, float, float, float], max_w: int) -> None:
        layout = PangoCairo.create_layout(ctx)
        layout.set_font_description(Pango.FontDescription(font_str))
        layout.set_alignment(Pango.Alignment.CENTER)
        layout.set_wrap(Pango.WrapMode.WORD_CHAR)
        layout.set_width(max_w * Pango.SCALE)
        layout.set_text(text, -1)
        _, ext = layout.get_pixel_extents()
        x = (frame_width - max_w) / 2.0
        y = y_center - ext.height / 2.0 - ext.y
        ctx.move_to(x, y)
        ctx.set_source_rgba(*rgba)
        PangoCairo.show_layout(ctx, layout)

    draw_centered(part_bn, f"Noto Sans Bengali Bold {int(24 * scale)}px", pill_y + pill_h / 2.0, (1, 1, 1, 1), pill_w)
    draw_centered("চলবে...", f"Noto Sans Bengali Bold {int(48 * scale)}px", card_y + 92 * scale, (0.98, 0.82, 0.45, 1.0), card_w - int(48 * scale))
    draw_centered(cta_bn, f"Noto Sans Bengali Bold {int(30 * scale)}px", card_y + 205 * scale, (1.0, 1.0, 1.0, 0.96), card_w - int(64 * scale))

    return _surface_to_rgba(surface)


def render_prop_banner(
    text_bn: str,
    width: int = 440,
    font_size: int = 30,
    color_rgb: tuple[int, int, int] = (128, 28, 22),
) -> np.ndarray:
    """Render crisp Bangla prop label (for deeds, newspapers, dates) inside a parchment badge."""
    pad_x = 26
    pad_y = 12
    tmp_surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, 10, 10)
    tmp_ctx = cairo.Context(tmp_surf)
    layout = PangoCairo.create_layout(tmp_ctx)
    desc = Pango.FontDescription(f"Noto Serif Bengali Bold {font_size}px")
    layout.set_font_description(desc)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_width((width - 2 * pad_x) * Pango.SCALE)
    layout.set_text(text_bn, -1)
    _, ext = layout.get_pixel_extents()

    box_w = min(width, max(200, ext.width + 2 * pad_x))
    box_h = max(48, ext.height + 2 * pad_y)
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, box_w + 16, box_h + 16)
    ctx = cairo.Context(surface)

    # Subtle drop shadow
    _rounded_rect(ctx, 8, 11, box_w, box_h, 14)
    ctx.set_source_rgba(0.05, 0.02, 0.01, 0.35)
    ctx.fill()

    # Warm parchment fill + thick dark-brown Video 1 border
    _rounded_rect(ctx, 8, 8, box_w, box_h, 14)
    ctx.set_source_rgba(0.96, 0.90, 0.76, 0.97)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.32, 0.20, 0.12, 0.95)
    ctx.set_line_width(3.0)
    ctx.stroke()

    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(desc)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_width((box_w - 2 * pad_x) * Pango.SCALE)
    layout.set_text(text_bn, -1)
    _, ext2 = layout.get_pixel_extents()
    ctx.move_to(8 + pad_x, 8 + (box_h - ext2.height) / 2.0 - ext2.y)
    r, g, b = color_rgb
    ctx.set_source_rgba(r / 255.0, g / 255.0, b / 255.0, 1.0)
    PangoCairo.show_layout(ctx, layout)
    return _surface_to_rgba(surface)
