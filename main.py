"""Sandbox entrypoint for predicted-crypto-race-02 (Python 3.13 stdlib only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def export_bind_receipt(bot_dir: Path, output_dir: Path) -> int:
    src = bot_dir / "PREDICTED.json"
    dst = output_dir / "PREDICTED.json"
    if not src.is_file():
        print(f"Missing bind receipt file: {src}", file=sys.stderr)
        return 1
    raw = src.read_bytes()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f"Invalid PREDICTED.json payload: {exc}", file=sys.stderr)
        return 1
    if not isinstance(parsed, dict) or "order" not in parsed or "receipt" not in parsed:
        print("PREDICTED.json must contain order and receipt objects", file=sys.stderr)
        return 1
    output_dir.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(raw)
    return 0


def main() -> int:
    bot_dir = Path(os.environ.get("MAKEFUN_BOT_DIR", "/bot"))
    output_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    return export_bind_receipt(bot_dir, output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
