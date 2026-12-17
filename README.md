# Piano Hand Studio

Turns a MIDI file into a top-down piano video: computer-generated hands play the keys in time, glowing purple
notes fall onto the keyboard, and a grand piano SoundFont plays the audio. Everything is free and open:
Blender, MakeHuman/MPFB hands (CC0), Salamander Grand Piano (CC-BY 3.0), GitHub Actions for rendering.

## Making a video (the usual way: on GitHub, nothing heavy runs on your PC)

1. Put the MIDI in a new song folder:
   ```bash
   python studio.py new moonlight path/to/moonlight.mid --title "Moonlight Sonata, 1st mvt"
   ```
   Then edit `songs/moonlight/song.toml`: composer, arrangement, `preset = "preview"` or `"final"`.
2. Commit and push. The **Studio render** workflow starts by itself, renders in parallel jobs, and publishes the
   MP4 plus a ready-made description (with the required credits) under **Releases**.
   You can also start it by hand: **Actions → Studio render → Run workflow**, song = `moonlight`.
3. Check the `preview` (720p, first 20 s). When it looks right, set `preset = "final"` and push again.

## Running locally (small tests)

```bash
python studio.py setup                       # downloads the SoundFont once
python studio.py plan moonlight --preset preview
python studio.py audio moonlight --preset preview
python studio.py render moonlight --preset preview --frames 100-100   # one test frame
python studio.py all moonlight --preset preview                       # everything (slow on a laptop)
```
Output goes to `build/<song>/<preset>/`.

## Files

| Path | What it is |
|---|---|
| `songs/<slug>/` | one folder per song: `song.mid` + `song.toml` |
| `presets.toml` | resolution, samples, frames per CI job |
| `channel.toml` | wordmark text shown at the bottom of every video |
| `studio.py` | the command line above |
| `studio/` | MIDI reading, hand split, fingering (Viterbi), hand/finger motion (FK on the real rig), audio |
| `blender/render_scene.py` | builds the scene from a plan and renders a frame range |
| `.github/workflows/studio.yml` | prepare → hand asset → parallel render → compose → Release |
| `PLAN.md` | design notes and current status |

Older v1 scripts are still in `scripts/` and `.github/workflows/render.yml`.

## Licences to respect

- Only use compositions that are in the public domain where you publish (composer died long enough ago), and a
  MIDI you made yourself or that is public domain / CC0 / CC-BY (credit it). Sheet-music sites' MIDIs are often
  copyrighted arrangements.
- Credit "Salamander Grand Piano by Alexander Holm (CC-BY 3.0)" in each description (`description.txt` does it).
