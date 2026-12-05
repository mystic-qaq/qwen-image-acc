"""Download and verify the exact public model files used by the benchmark."""

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    algorithm = hashlib.sha256() if entry["sha256"] else hashlib.sha1()
    if not entry["sha256"]:
        algorithm.update(f'blob {entry["size"]}\0'.encode())
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            algorithm.update(chunk)
    return algorithm.hexdigest() == (entry["sha256"] or entry["git_blob"])


def fetch(model, entry, root, mirrors):
    file_name = entry["path"]
    target = root / model["alias"] / file_name
    target.parent.mkdir(parents=True, exist_ok=True)
    if verified(target, entry):
        print(f"verified {model['alias']}/{file_name}", flush=True)
        return

    related = (target.parent / f".{target.name}.part")
    resource = quote(file_name, safe="/")
    repository = quote(model["repo"], safe="/")
    urls = {
        "modelscope": f"https://modelscope.cn/models/{repository}/resolve/master/{resource}",
        "mirror": f"https://hf-mirror.com/{repository}/resolve/{model['revision']}/{resource}",
        "hf": f"https://huggingface.co/{repository}/resolve/{model['revision']}/{resource}",
    }
    errors = []
    for mirror in mirrors:
        command = [
            "curl", "--fail", "--silent", "--show-error", "--location", "--continue-at", "-",
            "--connect-timeout", "10", "--speed-limit", "16384", "--speed-time", "60",
            "--retry", "2", "--output", str(related), urls[mirror],
        ]
        if related.exists() and related.stat().st_size >= entry["size"]:
            if verified(related, entry):
                os.replace(related, target)
                break
            related.unlink()
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0 and verified(related, entry):
            os.replace(related, target)
            break
        errors.append(f"{mirror}: {result.stderr.strip() or 'checksum/size mismatch'}")
        if related.exists() and (result.returncode in (33, 36) or result.returncode == 0):
            related.unlink()
    else:
        raise RuntimeError(f"{model['alias']}/{file_name}: {'; '.join(errors)}")
    print(f"ready {model['alias']}/{file_name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aliases", nargs="+")
    parser.add_argument("--root", type=Path, default=ROOT / "models")
    parser.add_argument("--mirrors", nargs="+", choices=("modelscope", "mirror", "hf"), default=("modelscope", "mirror", "hf"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--check", action="store_true", help="Verify only, without contacting any mirror")
    parser.add_argument("--denoise-only", action="store_true", help="Skip text-encoder assets for the rental worker")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "asset-lock.json").read_text(encoding="utf-8"))
    if invalid := set(args.aliases).difference(manifest):
        parser.error(f"unknown aliases {sorted(invalid)}")
    items = [
        (manifest[alias], entry) for alias in args.aliases for entry in manifest[alias]["files"]
        if not (args.denoise_only and entry["path"].startswith("text_encoder/"))
    ]
    if args.check:
        missing = [f"{model['alias']}/{entry['path']}" for model, entry in items if not verified(args.root / model["alias"] / entry["path"], entry)]
        if missing:
            raise SystemExit("Missing or invalid files:\n" + "\n".join(missing))
        print(f"verified {len(items)} files")
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        failures = []
        for future in [pool.submit(fetch, model, entry, args.root, args.mirrors) for model, entry in items]:
            try:
                future.result()
            except RuntimeError as error:
                failures.append(str(error))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
