"""Resumable, caption-only Serper evidence collection for MMFakeBench."""

import argparse
import getpass
import json
import random
import time
from collections import Counter
from pathlib import Path

from .serper import SerperError, cache_path_for, cached_search, load_serper_api_key


CLASSES = ("original", "textual_veracity_distortion", "visual_veracity_distortion", "mismatch")
DEFAULT_ANNOTATIONS = Path("data/MMFakeBench_val/source/MMFakeBench_val.json")
DEFAULT_CACHE = Path("data/evidence/serper_pilot/cache")
PILOT_MANIFEST = Path("data/evidence/serper_pilot/evidence.jsonl")
FULL_MANIFEST = Path("data/evidence/serper_full/evidence.jsonl")


def choose_samples(annotations: list[dict], per_class: int, seed: int) -> list[tuple[int, dict]]:
    """Use labels only to balance the pilot; never use them in search queries."""
    rng = random.Random(seed)
    chosen = []
    for label in CLASSES:
        candidates = [(index, row) for index, row in enumerate(annotations)
                      if row.get("fake_cls") == label]
        if len(candidates) < per_class:
            raise ValueError(f"Only {len(candidates)} rows for {label}; requested {per_class}")
        chosen.extend(rng.sample(candidates, per_class))
    return sorted(chosen, key=lambda item: item[0])


def caption_query(caption: str) -> str:
    """A deterministic caption-only query, independent of labels and image metadata."""
    return " ".join(caption.split()).strip()


def evidence_record(index: int, annotation: dict, result: dict, cache_path: Path) -> dict:
    organic = result["response"].get("organic", [])
    direct = []
    for item in organic[:5]:
        title, url, snippet = (str(item.get(key, "")).strip()
                               for key in ("title", "link", "snippet"))
        if url:
            direct.append(f"Source: {title} | URL: {url} | Snippet: {snippet or '(none)'}")
    return {
        "question_id": f"serper-{index}",
        "validation_index": index,
        "text": annotation["text"],
        "image_path": annotation["image_path"],
        "fake_cls": annotation["fake_cls"],
        "reference": "real" if annotation["fake_cls"] == "original" else "fake",
        "direct_evidence": direct,
        "inverse_evidence": [],
        "search_query": result["request"]["q"],
        "raw_response_path": str(cache_path),
        "retrieved_at_utc": result["retrieved_at_utc"],
    }


def write_manifest(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path,
                        help="Defaults to a separate pilot or full manifest")
    parser.add_argument("--all", action="store_true", help="Select every annotation")
    parser.add_argument("--per-class", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261011)
    parser.add_argument("--max-new-requests", type=int, default=20,
                        help="Hard cap on billable requests in this invocation")
    parser.add_argument("--delay-seconds", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.per_class <= 0 or args.max_new_requests < 0 or args.delay_seconds < 0:
        parser.error("per-class must be positive; request cap and delay must be nonnegative")

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    selected = list(enumerate(annotations)) if args.all else choose_samples(annotations, args.per_class, args.seed)
    output = args.output or (FULL_MANIFEST if args.all else PILOT_MANIFEST)
    if args.dry_run:
        if args.all:
            cached = sum(cache_path_for(caption_query(row["text"]), "search", args.cache_dir).is_file()
                         for _, row in selected)
            print(f"Selected {len(selected)} samples; cached={cached}; pending={len(selected) - cached}; "
                  "no API calls made.")
        else:
            for index, annotation in selected:
                print(f"{index:>4} {annotation['fake_cls']:<36} {caption_query(annotation['text'])}")
            print(f"Selected {len(selected)} samples; no API calls made.")
        return

    key = load_serper_api_key() if args.max_new_requests else None
    new_requests = 0
    records = []
    for position, (index, annotation) in enumerate(selected, 1):
        query = caption_query(annotation["text"])
        try:
            result, cache_path, hit = cached_search(query, "search", args.cache_dir, key)
        except SerperError as exc:
            if new_requests >= args.max_new_requests:
                print(f"Request cap reached before index {index}; resume with another capped run.")
                break
            if "SERPER_API_KEY is required" in str(exc) and new_requests < args.max_new_requests:
                key = getpass.getpass("Serper API key: ")
                try:
                    result, cache_path, hit = cached_search(query, "search", args.cache_dir, key)
                except SerperError as retry_exc:
                    print(f"Stopped at index {index}: {retry_exc}")
                    break
            else:
                print(f"Stopped at index {index}: {exc}")
                break
        if not hit:
            new_requests += 1
        records.append(evidence_record(index, annotation, result, cache_path))
        write_manifest(records, output)
        print(f"[{position}/{len(selected)}] index={index} "
              f"{'cached' if hit else 'fetched'} results={len(result['response'].get('organic', []))} "
              f"new_requests={new_requests}/{args.max_new_requests}", flush=True)
        if not hit and new_requests < args.max_new_requests:
            time.sleep(args.delay_seconds)
        if new_requests >= args.max_new_requests:
            # Continue over any subsequent cache hits, but do not make another request.
            key = None

    print(f"Manifest: {output}; saved={len(records)}/{len(selected)}; "
          f"new_requests={new_requests}; classes={dict(Counter(row['fake_cls'] for row in records))}")


if __name__ == "__main__":
    main()
