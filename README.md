# Bangla 2D Story Studio

A reusable **Hybrid AI 2D Animated Bangla Video Pipeline** (CLI + Web Studio UI) engineered to produce **9:16 vertical serialized stories** (4–7 parts, ≤ 2:45 min each) in a polished chibi 2D vector style with authentic **rural Bangladeshi Bangla dialect** narration.

## Key Features
- **Exact Polished Vertical Chibi Style:** Soft depth-of-field blurred 2D village backgrounds + consistent chibi character sprites (reference-conditioned via Gemini Image / Nano Banana or BYO PNGs) + animated story prop cutaways.
- **100% Free Multi-Voice Bangladeshi Bangla TTS:** Built on `edge-tts` (`bn-BD-NabanitaNeural`, `bn-BD-PradeepNeural`, plus pitch/rate character profiles for elderly mothers, stern brothers, sharp *bhabis*, and children).
- **Pixel-Perfect Bangla Subtitles:** Rendered with **PangoCairo + HarfBuzz + Noto Sans Bengali Bold** inside a dark rounded Reels/Shorts-safe box—zero broken *যুক্তবর্ণ* (conjuncts).
- **Copyright-Free Emotional BGM & SFX:** Auto-composed piano, cello, flute, and string scores rendered via **FluidSynth** (`sad_piano`, `nostalgic_village`, `tense_drama`, `cliffhanger_sting`) with automatic sidechain ducking under speech + procedural village SFX (`rain`, `night_crickets`, `footsteps`, `door_creak`, `plate_clink`, `heartbeat`).
- **Serialized Cliffhanger Outro:** Automatically adds a polished Bangla `"চলবে..."` + `"পরের পর্ব দেখতে পেজটি ফলো করুন"` card on Parts `1..N-1`.
- **Web Studio UI + CLI + Google Drive Auto-Upload:** Review/edit Bangla scripts in the browser, preview 9:16 MP4s, and upload finished episodes directly to Google Drive.

---

## System Setup (Ubuntu / Debian)

```bash
sudo apt-get update && sudo apt-get install -y \
  ffmpeg fonts-noto-core fonts-beng-extra \
  libcairo2-dev libpango1.0-dev python3-gi python3-gi-cairo \
  gir1.2-pango-1.0 gir1.2-pangocairo-1.0 \
  fluidsynth fluid-soundfont-gm

pip install -r requirements.txt
```

Set `GEMINI_API_KEY` (Google AI Studio) when generating new scripts or art automatically:
```bash
export GEMINI_API_KEY="your-ai-studio-key"
```
> Rendering episodes from an existing `series.json` + art assets (including the included pilot series) runs **100% free with zero API cost**.

---

## Quick Start

### 1. Launch the Web Studio UI
```bash
python3 -m studio.cli serve --port 8080
```
Open `http://127.0.0.1:8080` to generate new 4–7 part scripts, edit Bangla dialogue, inspect assets, render episodes, preview 9:16 videos, and upload to Google Drive.

### 2. CLI Workflow
```bash
# List projects
python3 -m studio.cli list

# Generate a new 5-part serialized rural Bangladeshi drama via Gemini
python3 -m studio.cli new-series \
  --premise "After their mother passes away, greedy siblings toss her old red tin box into the rain..." \
  --parts 5

# Generate consistent chibi character sprites, backgrounds, and props
python3 -m studio.cli generate-art mayer_tiner_baksho

# Render Part 1 (720x1280, or add --hd for 1080x1920, --upload to push to Google Drive)
python3 -m studio.cli render mayer_tiner_baksho --part 1 --upload

# Render every part in the series
python3 -m studio.cli render mayer_tiner_baksho --all
```

---

## Project Layout
```
studio/
├── config.py             # Video 1 visual presets, voice profiles, Drive defaults
├── schema.py             # Series -> Episode -> Scene -> DialogueLine dataclasses
├── script_gen.py         # Gemini 4–7 part rural Bangla storyboard generator
├── art_gen.py            # Gemini Image chibi generator + border flood-fill alpha matte
├── tts_engine.py         # Free Edge TTS multi-voice engine + 30Hz speech RMS envelope
├── music_sfx.py          # FluidSynth emotional BGM composer + procedural rural SFX
├── subtitle_renderer.py  # PangoCairo + HarfBuzz Bangla subtitle box & cliffhanger card
├── video_renderer.py     # 30fps hybrid 2D compositor & FFmpeg H.264/AAC pipeline
├── drive_uploader.py     # Google Drive auto-upload helper (`gdrive` CLI)
├── pipeline.py           # End-to-end orchestrator
├── cli.py                # Command-line interface
└── web/                  # FastAPI + single-page Web Studio UI
projects/
└── mayer_tiner_baksho/   # Included 5-part pilot series ("মায়ের ভাঙা টিনের বাক্স")
```
