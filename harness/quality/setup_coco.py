"""Verify the frozen COCO archive mirror and prepare validation captions and images."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile

from prepare_data import prepare_coco
from run_baselines import ROOT


def valid(file_path, entry):
    if not file_path.is_file() or file_path.stat().st_size != entry["size"]:
        return False
    with file_path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest() == entry["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "models" / "coco")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    spec = json.loads((args.data / "coco-source.json").read_text(encoding="utf-8-sig"))
    args.root.mkdir(parents=True, exist_ok=True)
    for entry in spec["files"]:
        path = args.root / entry["path"]
        if not valid(path, entry):
            if args.no_download:
                raise ValueError(f"{path}: missing or invalid COCO archive")
            partial = path.with_suffix(".part")
            url = f"https://hf-mirror.com/datasets/{spec['repo']}/resolve/{spec['revision']}/{entry['path']}"
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "10", "-C", "-", "-o", str(partial), url],
                check=True,
            )
            if not valid(partial, entry):
                raise ValueError(f"{partial}: checksum mismatch")
            partial.replace(path)
    captions_path = args.root / "annotations" / "captions_val2017.json"
    with ZipFile(args.root / "annotations_trainval2017.zip") as archive:
        archive.extract("annotations/captions_val2017.json", args.root)
    with ZipFile(args.root / "val2017.zip") as archive:
        images = [name for name in archive.namelist() if re.fullmatch(r"val2017/[0-9]{12}\.jpg", name)]
        if len(images) != 5000:
            raise ValueError(f"Unexpected size of the COCO validation image set: {len(images)}")
        for image in images:
            archive.extract(image, args.root)
    prepare_coco(captions_path, args.data)
    print(f"Verified and prepared {len(images)} COCO validation references.")


if __name__ == "__main__":
    main()
