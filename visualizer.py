"""CLI entry point for the local Roboflow-style YOLO dataset visualizer."""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

from app.server import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Roboflow-style YOLO dataset visualizer and bbox editor."
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets",
        help="Directory containing YOLO dataset folders (or a single dataset with data.yaml).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup.",
    )
    return parser.parse_args()


def _open_browser_soon(url: str) -> None:
    time.sleep(0.8)
    webbrowser.open(url)


def main() -> None:
    args = parse_args()
    datasets_dir = args.datasets_dir.resolve()
    if not datasets_dir.exists():
        raise SystemExit(f"Datasets directory does not exist: {datasets_dir}")

    app = create_app(datasets_dir)
    url = f"http://{args.host}:{args.port}"
    print(f"Serving datasets from: {datasets_dir}")
    print(f"Open: {url}")

    if not args.no_browser:
        threading.Thread(target=_open_browser_soon, args=(url,), daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
