"""Select failed or missing samples for a prompt-version recovery run."""

import json
from pathlib import Path


def select_recovery_records(records, previous_output):
    """Return records without any successful prediction in a prior JSONL file.

    A successful row must have both labels and no recorded error. If a sample
    has a successful row anywhere in the prior file, reuse it and do not call
    the model again. Error rows and missing sample IDs are selected for recovery.
    """
    previous_output = Path(previous_output)
    if not previous_output.is_file():
        raise FileNotFoundError(f"Previous result file not found: {previous_output}")

    successful_ids = set()
    for line_number, line in enumerate(previous_output.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in {previous_output} at line {line_number}: {exc}") from exc
        sample_id = row.get("sample_id")
        if (sample_id and not row.get("error") and row.get("predicted_binary")
                and row.get("predicted_class")):
            successful_ids.add(str(sample_id))

    recovery_records = [row for row in records
                        if str(row["sample_id"]) not in successful_ids]
    return recovery_records, successful_ids
