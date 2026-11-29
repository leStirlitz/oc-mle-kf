"""
Registry feed consumer.

In production this would connect to the RabbitMQ 'company-events' queue and
process messages as they arrive.  Here we replay the feed from data/feed.jsonl
(the same file the producer/publish.py script would have put onto the queue),
using the same message_id deduplication that a real consumer would apply.

Deduplication strategy
-----------------------
The registry feed provides at-least-once delivery — every line in feed.jsonl
has an AMQP message_id equal to SHA-256(line).  We track every message_id we
have already processed in the `processed_messages` table.  Reprocessing the
same file (or restarting after a crash) is therefore idempotent: duplicates
are detected early and skipped before any embedding or DB write.

Event ordering
--------------
Each event carries the time the upstream change happened (updatedAt).  When
two events for the same company arrive, we keep the one with the more recent
updatedAt value, regardless of feed order.

Usage
-----
    python consumer.py                        # process data/feed.jsonl
    python consumer.py --file custom.jsonl    # process a different file
    python consumer.py --batch-size 50        # embedding batch size
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import database
import embedder


def _message_id(raw_line: str) -> str:
    """SHA-256 of the raw line, matching the AMQP message_id the producer sets."""
    return hashlib.sha256(raw_line.encode()).hexdigest()


def _parse_line(line: str) -> dict | None:
    """Parse one JSONL line.  Returns None for bad/null lines."""
    try:
        obj = json.loads(line)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def run(feed_path: Path, batch_size: int = 32) -> None:
    """
    Process every event in feed_path and populate the database.

    Events are processed in two passes for efficiency:
      Pass 1 — scan all lines, skip already-processed, collect upsert candidates
      Pass 2 — batch-embed all new descriptions, then write to DB in a transaction
    """
    conn = database.get_connection()
    database.init_db(conn)

    lines = feed_path.read_text(encoding="utf-8").splitlines()
    print(f"Feed: {len(lines)} lines in {feed_path}")

    # --- Pass 1: collect new events, deduplicate by message_id and registration_number ---
    upserts: dict[str, dict] = {}  # registration_number → {event, raw_line}
    struck_off: list[tuple[str, str]] = []  # (registration_number, raw_line)
    skipped_duplicate = 0
    skipped_bad = 0
    skipped_no_reg = 0

    for raw_line in lines:
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        event = _parse_line(raw_line)
        if event is None:
            skipped_bad += 1
            continue

        reg_no = event.get("registrationNumber")
        if not reg_no:
            skipped_no_reg += 1
            continue

        msg_id = _message_id(raw_line)
        if database.is_processed(conn, msg_id):
            skipped_duplicate += 1
            continue

        event_type = event.get("type", "")

        if event_type == "company-struck-off":
            struck_off.append((reg_no, msg_id))

        elif event_type == "company-upserted":
            data = event.get("data")
            if not isinstance(data, dict) or not data.get("natureOfBusiness"):
                # No description to embed — skip for similarity search, but mark processed
                conn.execute(
                    "INSERT OR IGNORE INTO processed_messages (message_id) VALUES (?)", (msg_id,)
                )
                continue

            updated_at = str(event.get("updatedAt", ""))
            existing = upserts.get(reg_no)
            if existing is None or updated_at > existing["updated_at"]:
                upserts[reg_no] = {
                    "registration_number": reg_no,
                    "data": data,
                    "updated_at": updated_at,
                    "msg_id": msg_id,
                }

    print(
        f"Pass 1 complete — "
        f"{len(upserts)} new upserts, {len(struck_off)} struck-off, "
        f"{skipped_duplicate} duplicates skipped, "
        f"{skipped_bad} bad lines, {skipped_no_reg} missing reg no."
    )

    # --- Pass 2: batch-embed and write to DB ---
    upsert_list = list(upserts.values())
    total = len(upsert_list)

    if total == 0:
        print("Nothing new to embed.")
    else:
        print(f"Embedding {total} companies in batches of {batch_size}...")

    for start in range(0, total, batch_size):
        batch = upsert_list[start : start + batch_size]
        descriptions = [
            embedder.build_description(
                b["data"].get("natureOfBusiness", ""),
                b["data"].get("industry"),
            )
            for b in batch
        ]
        vectors = embedder.embed_batch(descriptions)

        with conn:  # transaction per batch
            for item, vector in zip(batch, vectors):
                database.upsert_company(
                    conn,
                    registration_number=item["registration_number"],
                    data=item["data"],
                    updated_at=item["updated_at"],
                    embedding=vector,
                )
                database.mark_processed(conn, item["msg_id"])

        done = min(start + batch_size, total)
        print(f"  {done}/{total} embedded", end="\r", flush=True)

    if total > 0:
        print()  # newline after the progress line

    # --- Handle struck-off events ---
    if struck_off:
        with conn:
            for reg_no, msg_id in struck_off:
                database.mark_struck_off(conn, reg_no)
                database.mark_processed(conn, msg_id)
        print(f"Marked {len(struck_off)} companies as struck off.")

    total_active = database.company_count(conn)
    print(f"Done. Database now has {total_active} active companies.")
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=Path("data/feed.jsonl"), help="Path to the JSONL feed file")
    parser.add_argument("--batch-size", type=int, default=32, help="Embedding batch size (default: 32)")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"Error: feed file not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    run(args.file, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
