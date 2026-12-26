"""End-to-end pipeline orchestrator for Bangla 2D Story Studio."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .art_gen import generate_series_assets
from .config import DEFAULT_DRIVE_FOLDER_ID, PROJECTS_DIR
from .drive_uploader import upload_video_to_drive
from .schema import SeriesSpec
from .script_gen import generate_series_script
from .video_renderer import render_episode


def get_project_dir(slug: str) -> Path:
    return PROJECTS_DIR / slug


def list_series() -> list[dict[str, Any]]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(PROJECTS_DIR.iterdir()):
        sj = p / "series.json"
        if sj.exists():
            spec = SeriesSpec.load(sj)
            rendered = [f.name for f in sorted((p / "output").glob("*.mp4"))] if (p / "output").exists() else []
            out.append(
                {
                    "slug": spec.slug,
                    "title_bn": spec.title_bn,
                    "title_en": spec.title_en,
                    "premise": spec.premise,
                    "parts": len(spec.episodes),
                    "rendered_files": rendered,
                }
            )
    return out


def create_new_series(premise: str, num_parts: int = 5, slug: str | None = None) -> tuple[SeriesSpec, Path]:
    spec = generate_series_script(premise=premise, num_parts=num_parts, slug=slug)
    proj_dir = get_project_dir(spec.slug)
    spec.save(proj_dir / "series.json")
    return spec, proj_dir


def run_episode_pipeline(
    slug: str,
    part_number: int,
    generate_missing_art: bool = False,
    upload_to_drive: bool = False,
    drive_parent_id: str = DEFAULT_DRIVE_FOLDER_ID,
    width: int | None = None,
    height: int | None = None,
) -> dict[str, Any]:
    proj_dir = get_project_dir(slug)
    spec = SeriesSpec.load(proj_dir / "series.json")
    ep = next((e for e in spec.episodes if e.part_number == part_number), None)
    if ep is None:
        raise ValueError(f"Part {part_number} not found in series '{slug}'.")

    if generate_missing_art:
        generate_series_assets(spec, proj_dir, overwrite=False)

    mp4_path = render_episode(spec, ep, proj_dir, width=width, height=height)
    result: dict[str, Any] = {"mp4_path": str(mp4_path), "slug": slug, "part_number": part_number}

    if upload_to_drive:
        result["drive"] = upload_video_to_drive(
            mp4_path,
            series_folder_name=f"Studio Output - {spec.title_en}",
            parent_folder_id=drive_parent_id,
        )
    return result
