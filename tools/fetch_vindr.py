"""Selective VinDr-Mammo download: only images with Mass / Suspicious Calcification boxes + some normals.

Run it yourself in a terminal (it asks for your PhysioNet password; nothing is stored):

    python tools/fetch_vindr.py --user <physionet-username>

Every DICOM is converted right after download to an 8-bit PNG (same percentile window as INbreast,
long side ``--max-side``) and the DICOM is deleted, so the disk only holds the small PNGs
(~1.5 MB each instead of ~20 MB). Re-running skips finished images.

Inputs : data/download/vindr_mammo/{finding_annotations,metadata}.csv (download them from the
         PhysioNet page by hand)
Outputs: data/raw/VinDr/images/<image_id>.png
         data/raw/VinDr/selection.csv  (which images and why)
         data/raw/VinDr/images.csv     (original size and scale per converted image)
"""

from __future__ import annotations

import argparse
import ast
import csv
import getpass
import random
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mammo.io_utils import imwrite, normalize_to_uint8, read_dicom  # noqa: E402
from mammo.preprocess import resize_max_side  # noqa: E402

BASE_URL = "https://physionet.org/files/vindr-mammo/1.0.0/images"
WANTED = {"Mass", "Suspicious Calcification"}


def select_images(csv_dir: Path, n_negatives: int, seed: int) -> list[dict]:
    """Images with a wanted box, plus ``n_negatives`` BI-RADS 1 images without any finding."""
    rows = list(csv.DictReader(open(csv_dir / "finding_annotations.csv", encoding="utf-8")))
    per_image: dict[str, dict] = {}
    for r in rows:
        cats = set(ast.literal_eval(r["finding_categories"]))
        info = per_image.setdefault(r["image_id"], {"image_id": r["image_id"], "study_id": r["study_id"],
                                                    "split": r["split"], "cats": set(), "birads": r["breast_birads"]})
        info["cats"] |= cats
    positives = [i for i in per_image.values() if i["cats"] & WANTED]
    normals = [i for i in per_image.values() if i["cats"] == {"No Finding"} and i["birads"] == "BI-RADS 1"]
    rng = random.Random(seed)
    negatives = rng.sample(sorted(normals, key=lambda i: i["image_id"]), min(n_negatives, len(normals)))
    out = [{**i, "reason": "+".join(sorted(i["cats"] & WANTED))} for i in positives]
    out += [{**i, "reason": "normal"} for i in negatives]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user", required=True, help="PhysioNet username")
    ap.add_argument("--csv-dir", default=str(ROOT / "data/download/vindr_mammo"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/VinDr"))
    ap.add_argument("--negatives", type=int, default=400, help="BI-RADS 1 images without findings")
    ap.add_argument("--max-side", type=int, default=2048, help="long side of the saved PNG")
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads")
    ap.add_argument("--min-free-gb", type=float, default=2.0, help="stop when the disk gets this full")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import requests

    out = Path(args.out)
    img_dir, tmp_dir = out / "images", out / "tmp"
    img_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    sel = select_images(Path(args.csv_dir), args.negatives, args.seed)
    with open(out / "selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "study_id", "split", "reason"])
        for i in sel:
            w.writerow([i["image_id"], i["study_id"], i["split"], i["reason"]])
    todo = [i for i in sel if not (img_dir / f"{i['image_id']}.png").exists()]
    print(f"selected {len(sel)} images ({sum(i['reason'] != 'normal' for i in sel)} with boxes); "
          f"{len(todo)} still to download (~{len(todo) * 19.7 / 1024:.0f} GB transfer, "
          f"~{len(todo) * 1.5 / 1024:.1f} GB on disk)")
    if not todo:
        return

    session = requests.Session()
    session.auth = (args.user, getpass.getpass(f"PhysioNet password for {args.user}: "))
    session.headers["User-Agent"] = "Wget/1.21"  # PhysioNet serves files to wget-like clients
    first = todo[0]
    r = session.head(f"{BASE_URL}/{first['study_id']}/{first['image_id']}.dicom", allow_redirects=True, timeout=60)
    if r.status_code in (401, 403):
        sys.exit(f"access denied ({r.status_code}): check username/password and that the DUA is signed")

    index_path = out / "images.csv"
    lock = threading.Lock()
    if not index_path.exists():
        index_path.write_text("image_id,orig_height,orig_width,scale\n", encoding="utf-8")
    stats = {"done": 0, "bytes": 0, "failed": []}
    t0 = time.time()
    stop = threading.Event()

    def fetch(item):
        if stop.is_set():
            return
        iid = item["image_id"]
        url = f"{BASE_URL}/{item['study_id']}/{iid}.dicom"
        tmp = tmp_dir / f"{iid}.dicom"
        last = None
        for attempt in range(5):
            try:
                with session.get(url, stream=True, timeout=120) as resp:
                    resp.raise_for_status()
                    with open(tmp, "wb") as f:
                        for block in resp.iter_content(1 << 20):
                            f.write(block)
                arr = read_dicom(tmp)
                h, w = arr.shape[:2]
                img, scale = resize_max_side(normalize_to_uint8(arr), args.max_side)
                imwrite(img_dir / f"{iid}.png", img)
                size = tmp.stat().st_size
                tmp.unlink()
                with lock:
                    with open(index_path, "a", encoding="utf-8") as f:
                        f.write(f"{iid},{h},{w},{scale:.8f}\n")
                    stats["done"] += 1
                    stats["bytes"] += size
                    n = stats["done"]
                    if n % 10 == 0 or n == len(todo):
                        rate = stats["bytes"] / max(1e-9, time.time() - t0) / 1e6
                        left = (len(todo) - n) * 19.7 / max(rate, 1e-3) / 3600
                        print(f"{n}/{len(todo)} images, {rate:.2f} MB/s, ~{left:.1f} h left", flush=True)
                    if shutil.disk_usage(out).free / 1e9 < args.min_free_gb:
                        print("disk almost full - stopping (re-run after freeing space)", flush=True)
                        stop.set()
                return
            except Exception as e:  # noqa: BLE001
                last = e
                if tmp.exists():
                    tmp.unlink()
                if isinstance(e, requests.HTTPError) and e.response is not None and e.response.status_code in (401, 403, 404):
                    break
                time.sleep(5 * (attempt + 1))
        with lock:
            stats["failed"].append(iid)
            print(f"failed {iid}: {last}", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(fetch, todo))
    print(f"finished: {stats['done']} converted, {len(stats['failed'])} failed"
          + (" - re-run the same command to retry" if stats["failed"] else ""))


if __name__ == "__main__":
    main()
