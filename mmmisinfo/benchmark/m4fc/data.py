"""Prepare a reproducible M4FC verdict-prediction subset and fixed evidence."""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "data" / "M4FC"
RAW_ROOT = DATA_ROOT / "raw"
IMAGE_ROOT = DATA_ROOT / "images"
EVIDENCE_ROOT = DATA_ROOT / "evidence"
OUTPUT_ROOT = ROOT / "results" / "m4fc_pilot_50"

M4FC_JSON_URL = "https://raw.githubusercontent.com/UKPLab/M4FC/main/data/M4FC.json"
RIS_URLS_URL = (
    "https://raw.githubusercontent.com/UKPLab/M4FC/main/"
    "data/retrieval_results/evidence_urls.json"
)
SUBTYPE_QUOTAS_50 = {
    "true": 25,
    "false (out-of-context)": 14,
    "false (manipulated/fake)": 8,
    "false (ai-generated)": 3,
}
EXTRA_FALSE_QUOTAS_20 = {
    "false (out-of-context)": 11,
    "false (manipulated/fake)": 6,
    "false (ai-generated)": 3,
}
MAX_EVIDENCE_PAGES = 20
MAX_EVIDENCE_CHARS = 1800
MAX_IMAGE_BYTES = 30 * 1024 * 1024
MAX_HTML_BYTES = 5 * 1024 * 1024
M4FC_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"
)


def _read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _read_jsonl(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _download(url: str, destination: Path, timeout=45, max_bytes=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "M4FC-pilot/1.0 (research evaluation)"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read((max_bytes + 1) if max_bytes else -1)
    if max_bytes and len(data) > max_bytes:
        raise ValueError(f"Download exceeds size limit ({max_bytes} bytes): {url}")
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return len(data)


def ensure_metadata(data_root=DATA_ROOT):
    """Fetch the public annotations and released RIS URL manifest if missing."""
    data_root = Path(data_root)
    raw_root = data_root / "raw"
    annotations = raw_root / "M4FC.json"
    ris_urls = raw_root / "evidence_urls.json"
    if not annotations.exists():
        _download(M4FC_JSON_URL, annotations, timeout=120)
    if not ris_urls.exists():
        _download(RIS_URLS_URL, ris_urls, timeout=120)
    return annotations, ris_urls


def _valid_image(path: Path):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Image preparation needs Pillow. Install it with: "
            "python3 -m pip install -r mmmisinfo/benchmark/m4fc/requirements.txt"
        ) from exc
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def _local_image_path(row, image_root=IMAGE_ROOT):
    original = Path(str(row["image_path"]))
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", original.name).strip("._")
    digest = hashlib.sha256(str(row["image_path"]).encode("utf-8")).hexdigest()[:10]
    return Path(image_root) / f"{digest}_{safe_name or 'image.bin'}"


def _download_image(row, image_root=IMAGE_ROOT):
    destination = _local_image_path(row, image_root)
    if _valid_image(destination):
        return destination, None
    errors = []
    urls = [row.get("image_url"), row.get("wayback_image_url")]
    for url in urls:
        if not url or url == "not enough information":
            continue
        temporary = destination.with_suffix(destination.suffix + ".download")
        try:
            result = subprocess.run(
                ["curl", "--fail", "--location", "--silent", "--show-error",
                 "--max-time", "35", "--max-filesize", str(MAX_IMAGE_BYTES),
                 "--user-agent", M4FC_USER_AGENT, "--output", str(temporary), url],
                capture_output=True, text=True, check=False,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.strip() or
                                   f"curl exited with {result.returncode}")
            if temporary.stat().st_size > MAX_IMAGE_BYTES:
                raise ValueError("Downloaded image exceeds size limit")
            if not _valid_image(temporary):
                raise ValueError("Downloaded file is not a valid image")
            temporary.replace(destination)
            return destination, None
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            temporary.unlink(missing_ok=True)
    return None, " | ".join(errors) or "No image URL supplied"


def _evidence_by_image(records):
    by_image = defaultdict(list)
    for record in records:
        image_path = record.get("image_path")
        url = str(record.get("raw_url", "")).strip()
        if image_path and url.startswith(("http://", "https://")):
            by_image[image_path].append(url)
    for image_path, urls in by_image.items():
        by_image[image_path] = list(dict.fromkeys(urls))[:MAX_EVIDENCE_PAGES]
    return by_image


def _candidate_pools(annotations):
    pools = defaultdict(list)
    for row in annotations:
        if (row.get("split") != "test"
                or row.get("claim_language") != "English"
                or row.get("task_verdict_prediction") is not True
                or row.get("verdict_coarse") not in {"true", "false"}
                or not str(row.get("claim", "")).strip()
                or not row.get("image_path")):
            continue
        subtype = str(row.get("verdict", "")).strip().lower()
        if subtype == "true":
            pool_key = "true"
        elif subtype in SUBTYPE_QUOTAS_50:
            pool_key = subtype
        else:
            continue
        pools[pool_key].append(row)
    return pools


def _sample_id(row):
    value = f"{row.get('split')}|{row.get('claim_language')}|{row.get('image_path')}"
    return "m4fc-" + hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]


def _downloadable_sample(annotations, evidence_urls, sample_count, seed,
                         image_root=IMAGE_ROOT):
    if sample_count != 50:
        raise ValueError("The prepared pilot uses 50 samples so the strata stay fixed.")
    pools = _candidate_pools(annotations)
    missing = {key: count for key, count in SUBTYPE_QUOTAS_50.items()
               if len(pools.get(key, [])) < count}
    if missing:
        raise ValueError(f"Not enough English test examples for the strata: {missing}")
    url_lookup = _evidence_by_image(evidence_urls)
    rng = random.Random(seed)
    selected = []
    image_failures = []
    for pool_key, required in SUBTYPE_QUOTAS_50.items():
        candidates = list(pools[pool_key])
        rng.shuffle(candidates)
        accepted = 0
        for row in candidates:
            local_path, error = _download_image(row, image_root)
            if error:
                image_failures.append({
                    "image_path": row["image_path"], "error": error,
                    "stratum": pool_key,
                })
                continue
            selected.append({
                "sample_id": _sample_id(row),
                "index": len(selected),
                "split": row["split"],
                "task": "verdict_prediction",
                "claim_language": row["claim_language"],
                "text": row["claim"].strip(),
                "image_path": str(local_path.relative_to(ROOT)),
                "source_image_path": row["image_path"],
                "ground_truth_binary": (
                    "True" if row["verdict_coarse"] == "true" else "False"),
                "ground_truth_coarse": row["verdict_coarse"],
                "verdict_subtype": row["verdict"],
                "fc_org": row.get("fc_org"),
                "fc_pub_date": row.get("fc_pub_date"),
                "evidence_urls": url_lookup.get(row["image_path"], []),
                "evidence": [],
                "evidence_hash": "",
            })
            accepted += 1
            if accepted >= required:
                break
        if accepted < required:
            _write_jsonl(Path(image_root).parent / "image_errors.jsonl",
                         image_failures)
            raise RuntimeError(
                f"Downloaded {accepted}/{required} valid images for `{pool_key}`. "
                "Check image_errors.jsonl and rerun prepare to try replacement URLs."
            )
    selected.sort(key=lambda row: row["index"])
    return selected, image_failures


def _fetch_and_extract(url, timeout=30):
    try:
        import trafilatura
    except ImportError as exc:
        raise RuntimeError(
            "Evidence extraction needs Trafilatura. Install it with: "
            "python3 -m pip install -r mmmisinfo/benchmark/m4fc/requirements.txt"
        ) from exc
    result = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error",
         "--max-time", str(timeout), "--max-filesize", str(MAX_HTML_BYTES),
         "--user-agent", M4FC_USER_AGENT, url],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[:500]
                           or f"curl exited with {result.returncode}")
    html = result.stdout[:MAX_HTML_BYTES + 1]
    if len(html) > MAX_HTML_BYTES:
        html = html[:MAX_HTML_BYTES]
    text = trafilatura.extract(
        html.decode("utf-8", errors="replace"), url=url,
        include_comments=False, include_tables=False, favor_precision=True,
    )
    return " ".join(text.split())[:MAX_EVIDENCE_CHARS] if text else ""


def _collect_evidence(records, evidence_root=EVIDENCE_ROOT, sleep_seconds=1.0):
    evidence_root = Path(evidence_root)
    cache_path = evidence_root / "page_cache.jsonl"
    failures_path = evidence_root / "page_failures.jsonl"
    evidence_root.mkdir(parents=True, exist_ok=True)
    cached_rows = _read_jsonl(cache_path)
    cache = {row["url"]: row for row in cached_rows if row.get("url")}
    failed_urls = set()
    for row in records:
        for url in row.get("evidence_urls", []):
            if url in cache:
                continue
            if url in failed_urls:
                continue
            try:
                text = _fetch_and_extract(url)
                item = {"url": url, "text": text, "error": None}
            except Exception as exc:
                item = {"url": url, "text": "",
                        "error": f"{type(exc).__name__}: {exc}"}
                failed_urls.add(url)
            cache[url] = item
            with cache_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            if item["error"]:
                with failures_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            time.sleep(max(0.0, sleep_seconds))

    for row in records:
        snippets = []
        for url in row.get("evidence_urls", []):
            item = cache.get(url, {})
            text = str(item.get("text", "")).strip()
            if text:
                snippets.append({"url": url, "text": text})
        row["evidence"] = snippets
        serialized = json.dumps(snippets, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":"))
        row["evidence_hash"] = hashlib.sha256(
            serialized.encode("utf-8")).hexdigest()
    return records, cache


def prepare_pilot(sample_count=50, seed=20261116, data_root=DATA_ROOT,
                  output_root=OUTPUT_ROOT, evidence_sleep=1.0):
    """Download metadata and the selected pilot assets; preserve IDs on reruns."""
    data_root = Path(data_root)
    output_root = Path(output_root)
    annotations_path, urls_path = ensure_metadata(data_root)
    annotations = _read_json(annotations_path)
    evidence_urls = _read_json(urls_path)
    manifest_path = output_root / "input_manifest.jsonl"

    if manifest_path.exists():
        records = _read_jsonl(manifest_path)
        if len(records) != sample_count:
            raise ValueError(
                f"Existing manifest has {len(records)} rows, expected {sample_count}. "
                "Move it before preparing a new sample."
            )
        for row in records:
            local_path = ROOT / row["image_path"]
            if not _valid_image(local_path):
                source = next((candidate for candidate in annotations
                               if candidate.get("image_path") == row["source_image_path"]), None)
                if source is None:
                    raise ValueError(f"Cannot recover image metadata for {row['sample_id']}")
                local_path, error = _download_image(source, data_root / "images")
                if error:
                    raise RuntimeError(f"Cannot download {row['sample_id']}: {error}")
                row["image_path"] = str(local_path.relative_to(ROOT))
    else:
        records, image_failures = _downloadable_sample(
            annotations, evidence_urls, sample_count, seed, data_root / "images")
        _write_jsonl(data_root / "image_errors.jsonl", image_failures)

    records, page_cache = _collect_evidence(
        records, data_root / "evidence", sleep_seconds=evidence_sleep)
    _write_jsonl(manifest_path, records)

    labels = Counter(row["ground_truth_coarse"] for row in records)
    subtypes = Counter(row["verdict_subtype"] for row in records)
    evidence_counts = Counter("with_evidence" if row["evidence"] else "no_evidence"
                              for row in records)
    config = {
        "schema": "m4fc-verdict-pilot-v1",
        "source": "UKPLab/M4FC official English-only imbalanced verdict-prediction test split",
        "seed": seed,
        "sample_count": len(records),
        "label_counts": dict(labels),
        "verdict_subtype_counts": dict(subtypes),
        "evidence_coverage": dict(evidence_counts),
        "evidence_source": "M4FC released Google reverse-image-search URL manifest",
        "serper_used": False,
        "conditions": ["baseline", "routed"],
        "model_calls": len(records) * 2,
        "retrieved_page_cache_entries": len(page_cache),
        "image_root": str((data_root / "images").relative_to(ROOT)),
        "manifest": str(manifest_path.relative_to(ROOT)),
    }
    _write_json(output_root / "run_config.json", config)
    return records, config


def prepare_additional_false(data_root=DATA_ROOT, output_root=OUTPUT_ROOT,
                             seed=20261117, evidence_sleep=1.0):
    """Prepare 20 new false English test items without changing the first manifest."""
    data_root = Path(data_root)
    output_root = Path(output_root)
    annotations_path, urls_path = ensure_metadata(data_root)
    annotations = _read_json(annotations_path)
    evidence_urls = _read_json(urls_path)
    manifest_path = output_root / "additional_false_20.jsonl"
    base_manifest = output_root / "input_manifest.jsonl"
    if not base_manifest.is_file():
        raise FileNotFoundError(
            f"Prepare the original 50-sample pilot first: {base_manifest}"
        )
    base_rows = _read_jsonl(base_manifest)
    excluded_ids = {row["sample_id"] for row in base_rows}
    excluded_paths = {row.get("source_image_path") for row in base_rows}

    if manifest_path.exists():
        records = _read_jsonl(manifest_path)
        if len(records) != sum(EXTRA_FALSE_QUOTAS_20.values()):
            raise ValueError(f"Existing extra manifest has {len(records)} rows; expected 20.")
        for record in records:
            image_path = ROOT / record["image_path"]
            if not _valid_image(image_path):
                source = next((row for row in annotations
                               if row.get("image_path") == record["source_image_path"]), None)
                if source is None:
                    raise ValueError(f"Cannot recover image metadata for {record['sample_id']}")
                image_path, error = _download_image(source, data_root / "images")
                if error:
                    raise RuntimeError(f"Cannot download {record['sample_id']}: {error}")
                record["image_path"] = str(image_path.relative_to(ROOT))
    else:
        pools = _candidate_pools(annotations)
        url_lookup = _evidence_by_image(evidence_urls)
        rng = random.Random(seed)
        records = []
        failures = []
        for subtype, quota in EXTRA_FALSE_QUOTAS_20.items():
            candidates = [row for row in pools[subtype]
                          if _sample_id(row) not in excluded_ids
                          and row.get("image_path") not in excluded_paths]
            rng.shuffle(candidates)
            accepted = 0
            for source in candidates:
                local_path, error = _download_image(source, data_root / "images")
                if error:
                    failures.append({"image_path": source["image_path"],
                                     "error": error, "stratum": subtype})
                    continue
                records.append({
                    "sample_id": _sample_id(source),
                    "index": len(base_rows) + len(records),
                    "split": source["split"],
                    "task": "verdict_prediction",
                    "claim_language": source["claim_language"],
                    "text": source["claim"].strip(),
                    "image_path": str(local_path.relative_to(ROOT)),
                    "source_image_path": source["image_path"],
                    "ground_truth_binary": "False",
                    "ground_truth_coarse": "false",
                    "verdict_subtype": source["verdict"],
                    "fc_org": source.get("fc_org"),
                    "fc_pub_date": source.get("fc_pub_date"),
                    "evidence_urls": url_lookup.get(source["image_path"], []),
                    "evidence": [],
                    "evidence_hash": "",
                })
                excluded_ids.add(_sample_id(source))
                excluded_paths.add(source.get("image_path"))
                accepted += 1
                if accepted == quota:
                    break
            if accepted < quota:
                _write_jsonl(data_root / "additional_image_errors.jsonl", failures)
                raise RuntimeError(
                    f"Downloaded {accepted}/{quota} new images for `{subtype}`. "
                    "See data/M4FC/additional_image_errors.jsonl."
                )

    records, page_cache = _collect_evidence(
        records, data_root / "evidence", sleep_seconds=evidence_sleep)
    _write_jsonl(manifest_path, records)
    labels = Counter(row["ground_truth_coarse"] for row in records)
    subtypes = Counter(row["verdict_subtype"] for row in records)
    coverage = Counter("with_evidence" if row["evidence"] else "no_evidence"
                       for row in records)
    config = {
        "schema": "m4fc-verdict-extra-false-v1",
        "source": "UKPLab/M4FC English verdict-prediction test split",
        "seed": seed,
        "sample_count": len(records),
        "label_counts": dict(labels),
        "verdict_subtype_counts": dict(subtypes),
        "evidence_coverage": dict(coverage),
        "evidence_source": "M4FC released Google reverse-image-search URL manifest",
        "serper_used": False,
        "excluded_original_sample_ids": len(excluded_ids) - len(records),
        "model_calls_for_two_conditions": len(records) * 2,
        "retrieved_page_cache_entries": len(page_cache),
        "manifest": str(manifest_path.relative_to(ROOT)),
    }
    _write_json(output_root / "additional_false_20_config.json", config)
    return records, config

