# Dataset Visualizer

Local Roboflow-style web visualizer and bounding-box editor for YOLO detection datasets (`.txt` + `data.yaml`). Runs 100% locally so images and labels never leave your machine.

## Requirements

- [uv](https://docs.astral.sh/uv/) (manages Python 3.11+ and dependencies automatically)

## Setup

```powershell
uv sync --python 3.12
```

## Run

```powershell
uv run python visualizer.py
```

By default this serves datasets under `./datasets` at `http://127.0.0.1:8000` and opens your browser.

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--datasets-dir` | `./datasets` | Folder containing one or more YOLO dataset subdirectories (or a single dataset folder with `data.yaml`) |
| `--host` | `127.0.0.1` | Bind host |
| `--port` | `8000` | Bind port |
| `--no-browser` | `false` | Start server without automatically opening a browser tab |

Example pointing at a specific dataset folder:

```powershell
uv run python visualizer.py --datasets-dir C:\path\to\datasets --port 8080 --no-browser
```

## Expected Dataset Structure

Place one or more YOLO detection datasets inside `datasets/`:

```text
datasets/
  my_dataset/
    data.yaml
    train/
      images/
      labels/
    valid/        # or val/
      images/
      labels/
    test/
      images/
      labels/
```

Ultralytics `images/<split>` + `labels/<split>` layouts are also supported. If a Roboflow `data.yaml` contains broken `../train/images` relative paths, the visualizer falls back to local split folders automatically and surfaces a warning banner.

## Features

- **Gallery view:** switch datasets, filter by split (`All` / `train` / `valid` / `test`), class, `Unlabeled`, QA tags, or filename search, with live bounding-box overlays on thumbnails.
- **Dataset health checks:** flags case-duplicate class names in `data.yaml`, broken relative split paths, and unknown class IDs in labels.
- **Annotator view:**
  - Left rail tabs: **Labels** (`Classes`, `Layers`, `Unused Classes`, `Tags`), **Attributes** (image dimensions, file size, paths), and **Raw Data** (live YOLO `.txt` and JSON preview).
  - Interactive HTML5 Canvas with cursor-centered zoom, pan, bounding-box creation, move, 8-handle resize, class reassignment, and undo/redo.
- **Safe writes:**
  - Bounding-box edits write atomically to YOLO `.txt` files only when you click **SAVE** (`Ctrl+S`). Coordinates are clamped to `[0, 1]`.
  - Image QA tags are saved separately to `<dataset>/.viz_tags.json` without modifying label files.

## Keyboard Shortcuts (Annotator)

| Key | Action |
| --- | --- |
| `V` | Select / Move / Resize mode |
| `B` | Draw new bounding box mode |
| `H` or hold `Space` + drag | Pan canvas |
| `1`–`9` | Switch active draw class (or reassign selected box) |
| `Delete` / `Backspace` | Delete selected box |
| `Ctrl+Z` / `Ctrl+Y` | Undo / Redo |
| `Ctrl+S` | Save changes to `.txt` |
| `E` | Show / hide all bounding boxes |
| `←` / `→` or `[` / `]` | Previous / Next image |
| `+` / `-` / `0` / `F` | Zoom in / out / fit to screen |
| `Esc` | Deselect box, or return to gallery |
| `?` | Toggle shortcuts overlay |

## Development

```powershell
uv run ruff check app tests visualizer.py
uv run ruff format --check app tests visualizer.py
uv run pytest -v
```
