#!/usr/bin/env python3
from pathlib import Path
import subprocess
import sys


def run_gdown(output_path: Path, file_id: str) -> None:
    url = f"https://drive.google.com/uc?id={file_id}"
    subprocess.run(
        ["gdown", "-O", str(output_path), url],
        check=True,
    )


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    data_dir = script_dir / "data"

    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
    else:
        print("'data' directory already exists.")

    downloads = [
        ("football-ball-detection.pt", "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V"),
        ("football-player-detection.pt", "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q"),
        ("football-pitch-detection.pt", "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"),
        ("0bfacc_0.mp4", "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF"),
        ("2e57b9_0.mp4", "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf"),
        ("08fd33_0.mp4", "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-"),
        ("573e61_0.mp4", "1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU"),
        ("121364_0.mp4", "1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu"),
    ]

    for filename, file_id in downloads:
        run_gdown(data_dir / filename, file_id)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FileNotFoundError:
        print("Error: 'gdown' command not found. Please install it first: pip install gdown")
        raise SystemExit(1)
    except subprocess.CalledProcessError as exc:
        print(f"Error: gdown failed with exit code {exc.returncode}")
        raise SystemExit(exc.returncode)
