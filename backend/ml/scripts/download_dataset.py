"""Download UKPLab/ProReviewer-Dataset from Hugging Face and save splits separately.

Tries `datasets.load_dataset` first; if Windows Application Control blocks
`pyarrow._compute`, downloads the official Parquet files via `huggingface_hub`
and caches readable JSONL.GZ splits via the Hugging Face Datasets Server API
with full resume/checkpoint support.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

DATASET_ID = "UKPLab/ProReviewer-Dataset"
ML_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ML_DIR / "data" / "raw"


def _fetch_split_jsonl_gz(split_name: str, expected_rows: int, out_gz: Path) -> int:
    """Download split rows from HF Datasets Server in 100-row pages with resume support."""
    part_path = out_gz.with_suffix(".part.jsonl")
    existing_rows = 0
    if part_path.exists():
        with part_path.open("r", encoding="utf-8") as fh:
            for _ in fh:
                existing_rows += 1

    offset = existing_rows
    mode = "a" if existing_rows > 0 else "w"
    with part_path.open(mode, encoding="utf-8") as out_f:
        while offset < expected_rows:
            length = min(100, expected_rows - offset)
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset={DATASET_ID}&config=default&split={split_name}&offset={offset}&length={length}"
            )
            last_err = None
            data = None
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "ResearchPilot-ML/1.0"})
                    with urllib.request.urlopen(req, timeout=30) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            if data is None:
                raise RuntimeError(f"Failed fetching {split_name} offset={offset}: {last_err}")

            rows = data.get("rows") or []
            if not rows:
                break
            for item in rows:
                out_f.write(json.dumps(item["row"], ensure_ascii=False) + "\n")
            offset += len(rows)
            if offset % 500 == 0 or offset >= expected_rows:
                print(f"  [{split_name}] {offset}/{expected_rows} rows")

    with part_path.open("rb") as f_in, gzip.open(out_gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    part_path.unlink(missing_ok=True)
    return offset


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UKPLab/ProReviewer-Dataset")
    parser.add_argument("--force", action="store_true", help="Re-download and overwrite existing raw splits")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW_DIR / "dataset_manifest.json"
    train_gz = RAW_DIR / "train.jsonl.gz"
    test_gz = RAW_DIR / "test.jsonl.gz"
    train_pq = RAW_DIR / "train.parquet"
    test_pq = RAW_DIR / "test.parquet"

    if not args.force and train_gz.exists() and test_gz.exists() and manifest_path.exists():
        print(f"Raw dataset already exists at {RAW_DIR}. Use --force to re-download.")
        return

    t0 = time.perf_counter()
    api = HfApi()
    info = api.dataset_info(DATASET_ID)
    revision = getattr(info, "sha", None) or "unknown"
    card_data = getattr(info, "card_data", None)
    license_info = getattr(card_data, "license", None) if card_data is not None else None
    if not license_info and getattr(info, "tags", None):
        for tag in info.tags:
            if str(tag).startswith("license:"):
                license_info = str(tag).split(":", 1)[1]
                break

    # Download official Parquet files from HF Hub
    pq_map = {
        "train": ("data/train-00000-of-00001.parquet", train_pq),
        "test": ("data/test-00000-of-00001.parquet", test_pq),
    }
    for sname, (repo_file, dst_pq) in pq_map.items():
        if args.force or not dst_pq.exists():
            cached_pq = hf_hub_download(
                repo_id=DATASET_ID,
                filename=repo_file,
                repo_type="dataset",
                revision=revision if revision != "unknown" else None,
            )
            shutil.copy2(cached_pq, dst_pq)
            print(f"Saved official Parquet '{sname}' -> {dst_pq} ({dst_pq.stat().st_size / (1024*1024):.2f} MB)")

    # Fetch split info for exact counts
    info_req = urllib.request.Request(
        f"https://datasets-server.huggingface.co/info?dataset={DATASET_ID}",
        headers={"User-Agent": "ResearchPilot-ML/1.0"},
    )
    with urllib.request.urlopen(info_req, timeout=30) as resp:
        ds_info = json.loads(resp.read().decode("utf-8"))["dataset_info"]["default"]

    splits_meta: dict[str, dict] = {}
    for sname in ("train", "test"):
        expected = int(ds_info["splits"][sname]["num_examples"])
        out_gz = train_gz if sname == "train" else test_gz
        out_pq = train_pq if sname == "train" else test_pq
        if args.force or not out_gz.exists():
            n_rows = _fetch_split_jsonl_gz(sname, expected, out_gz)
        else:
            n_rows = expected
        splits_meta[sname] = {
            "num_rows": n_rows,
            "columns": list(ds_info["features"].keys()),
            "parquet_path": str(out_pq),
            "parquet_size_bytes": out_pq.stat().st_size if out_pq.exists() else 0,
            "jsonl_gz_path": str(out_gz),
            "jsonl_gz_size_bytes": out_gz.stat().st_size,
        }

    elapsed = round(time.perf_counter() - t0, 2)
    manifest = {
        "dataset_id": DATASET_ID,
        "revision": revision,
        "license": license_info or "unspecified",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "splits": splits_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset manifest written to {manifest_path} (revision={revision}, license={license_info}, time={elapsed}s)")


if __name__ == "__main__":
    main()
