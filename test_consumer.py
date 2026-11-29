"""
Smoke tests for the consumer and database layer.

Run:  python test_consumer.py

Uses an in-memory SQLite database — no file I/O, safe to run anywhere.
"""

import hashlib
import json
import sqlite3
import sys

import sqlite_vec

import database
import embedder


def make_in_memory_conn() -> sqlite3.Connection:
    """Return a fresh in-memory connection with sqlite-vec loaded."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def test_init_db():
    conn = make_in_memory_conn()
    database.init_db(conn)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "companies" in tables, "companies table missing"
    assert "processed_messages" in tables, "processed_messages table missing"
    print("PASS  test_init_db")


def test_deduplication():
    """The same message_id must only be processed once."""
    conn = make_in_memory_conn()
    database.init_db(conn)

    msg_id = "abc123"
    assert not database.is_processed(conn, msg_id)
    database.mark_processed(conn, msg_id)
    conn.commit()
    assert database.is_processed(conn, msg_id)
    print("PASS  test_deduplication")


def test_upsert_keeps_latest():
    """When two events arrive for the same company, the newer updatedAt wins."""
    conn = make_in_memory_conn()
    database.init_db(conn)

    embedding = [0.0] * database.EMBEDDING_DIM

    # Insert old version
    database.upsert_company(
        conn,
        registration_number="SYN-TEST-001",
        data={"companyName": "Old Name", "natureOfBusiness": "old biz", "state": "KL", "industry": "Retail"},
        updated_at="2024-01-01T00:00:00+08:00",
        embedding=embedding,
    )
    conn.commit()

    # Insert newer version — should overwrite
    database.upsert_company(
        conn,
        registration_number="SYN-TEST-001",
        data={"companyName": "New Name", "natureOfBusiness": "new biz", "state": "KL", "industry": "Retail"},
        updated_at="2024-06-01T00:00:00+08:00",
        embedding=embedding,
    )
    conn.commit()

    row = database.get_company(conn, "SYN-TEST-001")
    assert row is not None
    assert row["company_name"] == "New Name", f"Expected 'New Name', got {row['company_name']}"
    print("PASS  test_upsert_keeps_latest")


def test_upsert_ignores_older():
    """An event older than the stored version must NOT overwrite it."""
    conn = make_in_memory_conn()
    database.init_db(conn)

    embedding = [0.0] * database.EMBEDDING_DIM

    database.upsert_company(
        conn,
        registration_number="SYN-TEST-002",
        data={"companyName": "Current Name", "natureOfBusiness": "current", "state": "KL", "industry": "Tech"},
        updated_at="2024-06-01T00:00:00+08:00",
        embedding=embedding,
    )
    conn.commit()

    # Older event arrives out of order — must be ignored
    database.upsert_company(
        conn,
        registration_number="SYN-TEST-002",
        data={"companyName": "Stale Name", "natureOfBusiness": "stale", "state": "KL", "industry": "Tech"},
        updated_at="2024-01-01T00:00:00+08:00",
        embedding=embedding,
    )
    conn.commit()

    row = database.get_company(conn, "SYN-TEST-002")
    assert row["company_name"] == "Current Name", f"Stale event overwrote current: {row['company_name']}"
    print("PASS  test_upsert_ignores_older")


def test_struck_off_excluded_from_results():
    """Struck-off companies must not appear in similarity search results."""
    conn = make_in_memory_conn()
    database.init_db(conn)

    # Insert a company and immediately strike it off
    embedding = [0.0] * database.EMBEDDING_DIM
    database.upsert_company(
        conn,
        registration_number="SYN-TEST-003",
        data={"companyName": "Struck Off Co", "natureOfBusiness": "whatever", "state": None, "industry": "Retail"},
        updated_at="2024-01-01T00:00:00+08:00",
        embedding=embedding,
    )
    database.mark_struck_off(conn, "SYN-TEST-003")
    conn.commit()

    row = database.get_company(conn, "SYN-TEST-003")
    assert row is None, "Struck-off company should not be returned by get_company"
    print("PASS  test_struck_off_excluded_from_results")


def test_embedder_builds_description():
    desc = embedder.build_description("Retail of textiles", "Retail", "Selangor")
    assert "Retail of textiles" in desc
    assert "Retail" in desc
    # State is intentionally excluded from embedding (see DESIGN.md)
    assert "Selangor" not in desc
    print("PASS  test_embedder_builds_description")


def test_embed_returns_correct_dimension():
    vec = embedder.embed("Test company in Malaysia")
    assert len(vec) == embedder.EMBEDDING_DIM, f"Expected {embedder.EMBEDDING_DIM} dims, got {len(vec)}"
    print("PASS  test_embed_returns_correct_dimension")


if __name__ == "__main__":
    tests = [
        test_init_db,
        test_deduplication,
        test_upsert_keeps_latest,
        test_upsert_ignores_older,
        test_struck_off_excluded_from_results,
        test_embedder_builds_description,
        test_embed_returns_correct_dimension,
    ]

    failures = 0
    for t in tests:
        try:
            t()
        except Exception as e:  # noqa: BLE001
            print(f"FAIL  {t.__name__}: {e}")
            failures += 1

    print(f"\n{len(tests) - failures}/{len(tests)} tests passed")
    sys.exit(1 if failures else 0)
