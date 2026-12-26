"""FastAPI backend for Bangla 2D Story Studio Web UI."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from ..config import DEFAULT_DRIVE_FOLDER_ID, PROJECTS_DIR, VOICE_PROFILES
from ..drive_uploader import upload_video_to_drive
from ..pipeline import create_new_series, get_project_dir, list_series, run_episode_pipeline
from ..schema import SeriesSpec

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Bangla 2D Story Studio", version="1.0.0")

# In-memory background job status store
JOBS: dict[str, dict[str, Any]] = {}


class CreateSeriesRequest(BaseModel):
    premise: str
    parts: int = 5
    slug: str | None = None


class RenderRequest(BaseModel):
    part_number: int = 1
    generate_missing_art: bool = False
    upload_to_drive: bool = False
    hd: bool = False


class UploadRequest(BaseModel):
    part_number: int = 1
    drive_folder_id: str = DEFAULT_DRIVE_FOLDER_ID


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/api/voices")
def get_voices() -> dict[str, Any]:
    return {"voices": VOICE_PROFILES}


@app.get("/api/series")
def api_list_series() -> dict[str, Any]:
    return {"series": list_series()}


@app.get("/api/series/{slug}")
def api_get_series(slug: str) -> dict[str, Any]:
    sj = get_project_dir(slug) / "series.json"
    if not sj.exists():
        raise HTTPException(status_code=404, detail="Series not found")
    spec = SeriesSpec.load(sj)
    out_dir = get_project_dir(slug) / "output"
    outputs = [f.name for f in sorted(out_dir.glob("*.mp4"))] if out_dir.exists() else []
    assets_dir = get_project_dir(slug) / "assets"
    assets = {
        "backgrounds": [f.name for f in sorted((assets_dir / "backgrounds").glob("*.png"))]
        if (assets_dir / "backgrounds").exists()
        else [],
        "characters": [f.name for f in sorted((assets_dir / "characters").glob("*.png"))]
        if (assets_dir / "characters").exists()
        else [],
        "props": [f.name for f in sorted((assets_dir / "props").glob("*.png"))]
        if (assets_dir / "props").exists()
        else [],
    }
    return {"series": spec.to_dict(), "outputs": outputs, "assets": assets}


@app.put("/api/series/{slug}")
def api_save_series(slug: str, payload: dict[str, Any]) -> dict[str, Any]:
    proj_dir = get_project_dir(slug)
    proj_dir.mkdir(parents=True, exist_ok=True)
    sj = proj_dir / "series.json"
    sj.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # Validate round-trip
    SeriesSpec.load(sj)
    return {"status": "saved", "slug": slug}


@app.post("/api/series/generate")
def api_generate_series(req: CreateSeriesRequest) -> dict[str, Any]:
    try:
        spec, _ = create_new_series(req.premise, num_parts=req.parts, slug=req.slug)
        return {"status": "created", "series": spec.to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/series/{slug}/render")
def api_render_episode(slug: str, req: RenderRequest) -> dict[str, Any]:
    sj = get_project_dir(slug) / "series.json"
    if not sj.exists():
        raise HTTPException(status_code=404, detail="Series not found")
    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {"id": job_id, "status": "running", "slug": slug, "part": req.part_number}

    def worker() -> None:
        try:
            w, h = (1080, 1920) if req.hd else (None, None)
            res = run_episode_pipeline(
                slug=slug,
                part_number=req.part_number,
                generate_missing_art=req.generate_missing_art,
                upload_to_drive=req.upload_to_drive,
                width=w,
                height=h,
            )
            JOBS[job_id].update({"status": "done", "result": res})
        except Exception as exc:
            JOBS[job_id].update({"status": "error", "error": str(exc)})

    threading.Thread(target=worker, daemon=True).start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str) -> dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JOBS[job_id]


@app.post("/api/series/{slug}/upload")
def api_upload_episode(slug: str, req: UploadRequest) -> dict[str, Any]:
    proj_dir = get_project_dir(slug)
    spec = SeriesSpec.load(proj_dir / "series.json")
    mp4 = proj_dir / "output" / f"{slug}_part{req.part_number}.mp4"
    if not mp4.exists():
        raise HTTPException(status_code=404, detail=f"Rendered MP4 not found: {mp4.name}")
    try:
        res = upload_video_to_drive(
            mp4,
            series_folder_name=f"Studio Output - {spec.title_en}",
            parent_folder_id=req.drive_folder_id,
        )
        return {"status": "uploaded", "drive": res}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/media/{slug}/output/{filename}")
def api_stream_output(slug: str, filename: str) -> FileResponse:
    p = (PROJECTS_DIR / slug / "output" / filename).resolve()
    if not p.exists() or not str(p).startswith(str(PROJECTS_DIR.resolve())):
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/media/{slug}/assets/{category}/{filename}")
def api_asset_image(slug: str, category: str, filename: str) -> FileResponse:
    if category not in ("backgrounds", "characters", "props"):
        raise HTTPException(status_code=400, detail="Invalid asset category")
    p = (PROJECTS_DIR / slug / "assets" / category / filename).resolve()
    if not p.exists() or not str(p).startswith(str(PROJECTS_DIR.resolve())):
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(p, media_type="image/png")
