"""Build contact sheets of cropped text regions for human audit of B2b spans.

Reads audit_b2b.json (span -> subset boxes) and crops the union region from the
run's images, 2x upscaled, 8 cells per sheet (2 cols x 4 rows, row-major).
Cell order matches the printed index list; labels are kept in a sidecar json.
"""

import argparse
import json
from pathlib import Path

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b2b", type=Path, required=True)
    parser.add_argument("--roots", type=Path, required=True, help="json: run key -> images dir")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="*", default=None)
    args = parser.parse_args()
    b2b = json.loads(args.b2b.read_text(encoding="utf-8"))
    roots = json.loads(args.roots.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for run, spans in b2b.items():
        if args.runs and run not in args.runs:
            continue
        root = Path(roots[run])
        cells = []
        for index, span in enumerate(spans):
            image = Image.open(root / f"{span['id']}_42.png").convert("RGB")
            boxes = span["boxes"] or [[0, 0, image.width, image.height]]
            x0 = max(0, int(min(b[0] for b in boxes)) - 12)
            y0 = max(0, int(min(b[1] for b in boxes)) - 12)
            x1 = min(image.width, int(max(b[2] for b in boxes)) + 12)
            y1 = min(image.height, int(max(b[3] for b in boxes)) + 12)
            crop = image.crop((x0, y0, x1, y1))
            crop = crop.resize((crop.width * 2, crop.height * 2), Image.LANCZOS)
            cells.append((index, span, crop))
        for start in range(0, len(cells), 8):
            chunk = cells[start:start + 8]
            width = 760
            heights = []
            resized = []
            for _, _, crop in chunk:
                scale = width / crop.width
                h = max(60, int(crop.height * scale))
                resized.append(crop.resize((width, h), Image.LANCZOS))
                heights.append(h)
            rows = 4
            cols = 2
            cell_h = [0] * rows
            for i, h in enumerate(heights):
                cell_h[i // cols] = max(cell_h[i // cols], h)
            sheet = Image.new("RGB", (width * cols + 30, sum(cell_h) + 10 * rows), "white")
            y = 5
            for r in range(rows):
                x = 5
                for c in range(cols):
                    i = r * cols + c
                    if i < len(resized):
                        sheet.paste(resized[i], (x, y))
                    x += width + 20
                y += cell_h[r] + 10
            name = run.replace("/", "_").replace("\\", "_")
            sheet.save(args.out / f"{name}_{start // 8}.png")
        sidecar = [{"cell": i, "id": s["id"], "span": s["span"], "target": s["target"],
                    "predicted": s["predicted"], "edits": s["compact_edits"], "characters": s["characters"]}
                   for i, s, _ in cells]
        (args.out / f"{name}_index.json").write_text(json.dumps(sidecar, ensure_ascii=False, indent=1), encoding="utf-8")
        print(run, len(cells), "cells ->", (len(cells) + 7) // 8, "sheets")


if __name__ == "__main__":
    main()