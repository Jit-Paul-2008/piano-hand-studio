# Piano Hand Studio

Automated MIDI-to-video pipeline that renders top-down 88-key piano performances with IK-synchronized 3D forearms/hands (CC0 MakeHuman/MPFB2 asset), glowing per-key lighting, falling-note visuals, particle bursts, and physically-modeled stereo piano audio.

## Architecture

1. **`scripts/synth_piano.py`** — Synthesizes any `.mid` file into stereo 44.1 kHz WAV audio with multi-partial piano harmonics, string inharmonicity, hammer transients, key panning, and hall reverb.
2. **`scripts/midi_fingering.py`** — Splits notes into Left/Right hands, solves anatomical 5-finger assignments (`1–5`) for chords and melodies, and plans smooth wrist/elbow/fingertip IK trajectories (`output/performance_plan.json`).
3. **`scripts/build_hand_asset.py`** — Generates a CC0 rigged forearm+hand `.blend` asset (`assets/piano_hands.blend`) using MPFB2 with a lightweight procedural skin shader.
4. **`scripts/build_blender_scene.py`** — Builds the beveled 88-key grand piano, attaches arm/finger IK constraints, keyframes key depressions + violet/blue emission, and renders bottom-half frames (`--start-frame` / `--end-frame` supported for parallel sharding).
5. **`scripts/render_visualizer.py`** — Renders the glowing purple falling-note bars, key-impact flares, smoky particle bursts, and intro/outro title cards, then composites everything with FFmpeg.
6. **`.github/workflows/render.yml`** — GitHub Actions workflow that shards Blender frame rendering across 16 parallel runners and outputs the final `.mp4` artifact.

## Local Quickstart

```bash
.venv/bin/python scripts/create_demo_midi.py
.venv/bin/python scripts/synth_piano.py assets/demo_song.mid output/demo_audio.wav
.venv/bin/python scripts/midi_fingering.py
env BLENDER_USER_RESOURCES=.tools/blender_user .tools/blender/blender -b --python scripts/build_blender_scene.py -- \
  --hand-blend assets/piano_hands.blend \
  --plan output/performance_plan.json \
  --render-dir output/frames \
  --res-x 1280 --res-y 720 --samples 4
.venv/bin/python scripts/render_visualizer.py --res-x 1280 --res-y 720
```

## Running on GitHub Actions

Push this repository (including `assets/piano_hands.blend` and your `.mid` file) to GitHub, open **Actions → Render Piano Video → Run workflow**, and pass your MIDI path, title, resolution (`1920x1080`), and FPS (`30` or `60`).
