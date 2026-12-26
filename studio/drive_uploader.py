"""Google Drive auto-uploader using the pre-configured `gdrive` CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from .config import DEFAULT_DRIVE_FOLDER_ID


def ensure_drive_subfolder(parent_id: str, folder_name: str) -> str:
    """Return existing subfolder ID by name inside parent_id, or create it."""
    if not shutil.which("gdrive"):
        raise RuntimeError("`gdrive` CLI is not installed on PATH.")

    def _find() -> str | None:
        res = subprocess.run(
            ["gdrive", "readonly", "ls", parent_id, "--json"],
            check=True,
            capture_output=True,
            text=True,
        )
        for it in json.loads(res.stdout or "[]"):
            if it.get("name") == folder_name and it.get("mimeType") == "application/vnd.google-apps.folder":
                return it["id"]
        return None

    existing = _find()
    if existing:
        return existing

    subprocess.run(
        ["gdrive", "mutate", "mkdir", folder_name, "--parent", parent_id],
        check=True,
        capture_output=True,
        text=True,
    )
    created_id = _find()
    if not created_id:
        raise RuntimeError(f"Created Drive subfolder '{folder_name}', but could not resolve its ID.")
    return created_id


def upload_video_to_drive(
    video_path: Path,
    series_folder_name: str = "Generated Episodes",
    parent_folder_id: str = DEFAULT_DRIVE_FOLDER_ID,
) -> dict[str, str]:
    """Upload a rendered MP4 episode into a subfolder under the user's Bangla 2D animated video Drive folder."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    target_folder_id = ensure_drive_subfolder(parent_folder_id, series_folder_name)
    subprocess.run(
        ["gdrive", "mutate", "upload", str(video_path), "--parent", target_folder_id],
        check=True,
        capture_output=True,
        text=True,
    )
    res = subprocess.run(
        ["gdrive", "readonly", "ls", target_folder_id, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    matches = [it for it in json.loads(res.stdout or "[]") if it.get("name") == video_path.name]
    matches.sort(key=lambda x: x.get("modifiedTime", ""), reverse=True)
    fid = matches[0]["id"] if matches else ""
    return {
        "file_id": fid,
        "folder_id": target_folder_id,
        "name": video_path.name,
        "url": f"https://drive.google.com/file/d/{fid}/view" if fid else f"https://drive.google.com/drive/folders/{target_folder_id}",
    }
