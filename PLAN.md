# Pipeline v2 — build plan / handoff

Goal: fully synthetic videos in the style of Gabriel Piano's "All I Need" (top-down, dark room, glowing keys,
purple falling notes with bloom and smoke, real-looking hands). Reusable: drop a MIDI into `songs/<slug>/`,
push, and GitHub Actions renders it. Everything free. Phases 2–3 (data-driven motion, AI realism pass on a free
Kaggle GPU) come later.

## Findings (2026-12-17)
- The old v1 render (CI run 50061730900) has broken, mangled fingers: per-finger IK targets collapse. Fix: **FK fingers**.
- Rig `assets/piano_hands.blend`: objects Human (mesh), Human.rig, WhiteSleeves. Bones: lowerarm01/02, wrist,
  metacarpal1-4, finger{1..5}-{1,2,3}.{L,R}. The rest pose is already curled (and over-curled: finger2-3 tip points back).
  Key tops are at z=0, the wrist sits at z≈0.078, fingertips at z≈0. Hand ≈ 7.3 cm across the tips.
- The repo is PRIVATE, so 2000 free Actions minutes a month. v1 used ~400 min per 30 s clip. A public repo gets unlimited free minutes.
- Audio: Salamander Grand SF2 (CC-BY 3.0, credit Alexander Holm) at `.tools/sf2/` (downloaded from freepats,
  310 MB tar.xz). Renderer: pip `tinysoundfont` (install with `--no-deps`; its pyaudio dependency is not needed).

## Architecture (target)
- `songs/<slug>/song.mid` + `song.toml` (title, subtitle, credit, preset, overrides). `songs/_template/`.
- `presets.toml`: `preview` (720p, low samples, first N seconds) and `final` (1080p).
- `studio/` package: keyboard.py (geometry), midi_io.py, fingering.py, motion.py (FK plan: wrist pose plus
  per-finger flex/spread, using `assets/hand_calibration.json`), audio.py (SF2 + polish), config.py.
- `blender/calibrate_hand.py`: measures fingertip position against MCP flex/spread per finger and writes the calibration JSON.
- `blender/render_scene.py`: keys floating in a black void (no case), emissive pressed keys (Cycles lights the hands),
  emissive rounded note blocks falling onto the back edge of the keys, compositor glare, FK hand keyframes.
- `studio.py` CLI: `new <slug> <midi>`, `plan`, `audio`, `preview`, `render --chunk i/n`, `compose`.
- Workflow: dispatch with `song`, or on push to songs/**; dynamic chunk count; publishes the MP4 to a GitHub Release.

## Status (2026-12-17, evening)
- [x] package + CLI (`studio.py`: setup/new/plan/audio/render/compose/all/matrix), `presets.toml`, `channel.toml`, `songs/<slug>/song.toml`
- [x] FK motion: per-finger damped least-squares on the real rig, joint limits per finger, auto-levelled relaxed pose
      (all tips 60 mm under the wrist, thumb tucked forward). Strike accuracy p95 ≈ 3–9 mm (white key = 22 mm).
      Wide chords (>18.5 cm) still miss by up to ~2 cm: tune `split_hands` or allow arpeggiation.
- [x] calibration: not needed; `blender/export_rig.py` exports the rest pose and the FK in `studio/handmodel.py` matches Blender to 0.0 mm.
- [x] new scene look (`blender/render_scene.py`): void, glowing keys, falling purple notes clipped at the key back
      edge, flares, bloom, AgX. Keyframes are written in bulk (fcurve foreach_set).
- [x] audio (`studio/audio.py`): Salamander SF2 via tinysoundfont, pedal and velocity, light reverb, -1 dBFS.
- [x] workflow `.github/workflows/studio.yml`: prepare → hands (MPFB asset, cached) → render matrix → compose → Release.
- [x] CI test run 50081673597 (branch v2-pipeline): preview 20 s 720p, 10 jobs x 60 frames, ~8 s/frame on the runners,
      ~19 min wall clock, Release `mahabharat-preview-run1`. Estimate for final (1080p, 32 spp, motion blur): ~30-45 s/frame,
      i.e. ~3000+ runner-minutes per 3-minute song -> needs a PUBLIC repo (private quota is 2000 min/month).
- [x] Bare forearms (`assets/piano_hands_bare.blend`, built in CI, cached): arms leave the frame cleanly.
- [ ] Hands look slightly small/child-like: scale the asset ~1.12 (re-export hand_rig.json) and test.
- [ ] Fingers fan out too much on some chords: lower spread weight / prefer flex in the solver.
- [ ] Merge v2-pipeline into main so "Run workflow" appears in the Actions tab (user's call).
- [ ] Look polish: more saturated notes, smoke wisps at the impact point, softer key light, skin SSS check.
- [ ] Realism phase 2: small finger/wrist noise, finger lift between notes, hand idle motion; phase 3: AI pass on Kaggle.

## Notes
- Local machine: Celeron N4500 (2 cores, no AVX): OIDN costs ~10 s per frame here. Use CI for anything bigger than test frames.
- Another tool on this machine was running the v1 scripts during this session; v2 leaves `scripts/` and `assets/*.mid` in place.
- Render time is dominated by the denoiser on weak CPUs; `denoising_prefilter = FAST`.
