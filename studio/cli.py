"""CLI entrypoint for Bangla 2D Story Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .art_gen import generate_series_assets, remove_solid_background_to_rgba
from .config import DEFAULT_DRIVE_FOLDER_ID
from .drive_uploader import upload_video_to_drive
from .pipeline import create_new_series, get_project_dir, list_series, run_episode_pipeline
from .schema import SeriesSpec


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bangla-studio",
        description="Bangla 2D Story Studio — Hybrid AI 9:16 Serialized Bangla Video Generator",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List all story series in projects/")

    p_new = sub.add_parser("new-series", help="Generate a 4-7 part Bangla story script using Gemini")
    p_new.add_argument("--premise", required=True, help="Short premise or theme for the story")
    p_new.add_argument("--parts", type=int, default=5, help="Number of parts (4-7)")
    p_new.add_argument("--slug", default=None, help="Optional ASCII project slug")

    p_art = sub.add_parser("generate-art", help="Generate missing Video-1 chibi art assets via Gemini Image")
    p_art.add_argument("slug", help="Project slug")
    p_art.add_argument("--overwrite", action="store_true", help="Regenerate existing art files")

    p_matte = sub.add_parser("matte", help="Extract transparent RGBA sprite from a solid-bg PNG")
    p_matte.add_argument("src", type=Path)
    p_matte.add_argument("dst", type=Path)

    p_ren = sub.add_parser("render", help="Render an episode MP4 (free Edge TTS + emotional BGM/SFX + 2D animation)")
    p_ren.add_argument("slug", help="Project slug")
    p_ren.add_argument("--part", type=int, default=1, help="Episode part number (1..N)")
    p_ren.add_argument("--all", action="store_true", help="Render all episodes in the series")
    p_ren.add_argument("--generate-art", action="store_true", help="Generate missing art via Gemini before rendering")
    p_ren.add_argument("--upload", action="store_true", help="Auto-upload rendered MP4 to Google Drive")
    p_ren.add_argument("--drive-folder", default=DEFAULT_DRIVE_FOLDER_ID, help="Target Google Drive parent folder ID")
    p_ren.add_argument("--hd", action="store_true", help="Export in 1080x1920 Full HD instead of 720x1280")

    p_up = sub.add_parser("upload", help="Upload a rendered MP4 episode to Google Drive")
    p_up.add_argument("mp4", type=Path, help="Path to rendered MP4 file")
    p_up.add_argument("--folder-name", default="Generated Episodes", help="Subfolder name inside Drive folder")
    p_up.add_argument("--drive-folder", default=DEFAULT_DRIVE_FOLDER_ID, help="Parent Drive folder ID")

    p_web = sub.add_parser("serve", help="Launch the Bangla 2D Story Studio Web UI")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.cmd == "list":
        print(json.dumps(list_series(), ensure_ascii=False, indent=2))
    elif args.cmd == "new-series":
        spec, proj_dir = create_new_series(args.premise, num_parts=args.parts, slug=args.slug)
        print(f"Created series '{spec.title_bn}' ({spec.slug}) with {len(spec.episodes)} parts at {proj_dir}")
    elif args.cmd == "generate-art":
        proj_dir = get_project_dir(args.slug)
        spec = SeriesSpec.load(proj_dir / "series.json")
        manifest = generate_series_assets(spec, proj_dir, overwrite=args.overwrite)
        print(f"Generated {len(manifest)} art assets in {proj_dir / 'assets'}")
    elif args.cmd == "matte":
        out = remove_solid_background_to_rgba(args.src, args.dst)
        print(f"Saved transparent RGBA sprite -> {out}")
    elif args.cmd == "render":
        w, h = (1080, 1920) if args.hd else (None, None)
        proj_dir = get_project_dir(args.slug)
        spec = SeriesSpec.load(proj_dir / "series.json")
        parts = [ep.part_number for ep in spec.episodes] if args.all else [args.part]
        for pt in parts:
            res = run_episode_pipeline(
                slug=args.slug,
                part_number=pt,
                generate_missing_art=args.generate_art,
                upload_to_drive=args.upload,
                drive_parent_id=args.drive_folder,
                width=w,
                height=h,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "upload":
        res = upload_video_to_drive(args.mp4, series_folder_name=args.folder_name, parent_folder_id=args.drive_folder)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("studio.web.app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
