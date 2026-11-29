"""
SQLite + sqlite-vec database layer for the company recommendation system.

Replaces Postgres + pgvector (the Docker-based production stack) with a
local SQLite database extended with the sqlite-vec vector-search extension.
The vector-search interface (cosine similarity, nearest-neighbour lookup) is
semantically identical; swapping back to Postgres + pgvector requires only
changing the connection string and the extension-load calls.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import sqlite_vec

DB_PATH = Path("data/companies.db")
EMBEDDING_DIM = 384  # BAAI/bge-small-en-v1.5


def get_connection() -> sqlite3.Connection:
    """Return a connection with sqlite-vec loaded and WAL mode enabled."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row

    # Load the sqlite-vec extension (provides vec0 virtual tables)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    # WAL mode gives better concurrent read performance
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Create all tables if they do not already exist."""
    conn.executescript(f"""
        -- Core company records (latest version wins, keyed by registration number)
        CREATE TABLE IF NOT EXISTS companies (
            id                   INTEGER PRIMARY KEY AUTOINCREMENT,
            registration_number  TEXT    UNIQUE NOT NULL,
            company_name         TEXT    NOT NULL,
            nature_of_business   TEXT    NOT NULL DEFAULT '',
            state                TEXT,
            industry             TEXT,
            updated_at           TEXT    NOT NULL,
            struck_off           INTEGER NOT NULL DEFAULT 0
        );

        -- Deduplication table: one row per message_id already processed.
        -- The feed delivers at-least-once; this prevents double-processing.
        CREATE TABLE IF NOT EXISTS processed_messages (
            message_id TEXT PRIMARY KEY
        );

        -- sqlite-vec virtual table for approximate nearest-neighbour search.
        -- Each row's rowid matches the corresponding companies.id.
        CREATE VIRTUAL TABLE IF NOT EXISTS company_embeddings USING vec0(
            description_embedding FLOAT[{EMBEDDING_DIM}]
        );
    """)
    conn.commit()


def is_processed(conn: sqlite3.Connection, message_id: str) -> bool:
    """Return True if this message_id has already been handled."""
    row = conn.execute(
        "SELECT 1 FROM processed_messages WHERE message_id = ?", (message_id,)
    ).fetchone()
    return row is not None


def mark_processed(conn: sqlite3.Connection, message_id: str) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO processed_messages (message_id) VALUES (?)", (message_id,)
    )


def upsert_company(
    conn: sqlite3.Connection,
    registration_number: str,
    data: dict[str, Any],
    updated_at: str,
    embedding: list[float],
) -> None:
    """
    Insert or update a company record and its embedding.

    If the incoming updatedAt is older than what we already have, we skip the
    update — this respects the event ordering semantics from the registry feed.
    """
    existing = conn.execute(
        "SELECT id, updated_at FROM companies WHERE registration_number = ?",
        (registration_number,),
    ).fetchone()

    if existing and existing["updated_at"] >= updated_at:
        # We already have a newer (or equal) version — skip
        return

    company_name = data.get("companyName", "")
    nature_of_business = data.get("natureOfBusiness", "")
    state = data.get("state")
    industry = data.get("industry")

    if existing:
        conn.execute(
            """UPDATE companies
               SET company_name = ?, nature_of_business = ?, state = ?,
                   industry = ?, updated_at = ?, struck_off = 0
               WHERE registration_number = ?""",
            (company_name, nature_of_business, state, industry, updated_at, registration_number),
        )
        company_id = existing["id"]
    else:
        cur = conn.execute(
            """INSERT INTO companies
               (registration_number, company_name, nature_of_business, state, industry, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (registration_number, company_name, nature_of_business, state, industry, updated_at),
        )
        company_id = cur.lastrowid

    # Upsert the embedding: delete existing row first (vec0 virtual tables
    # do not support INSERT OR REPLACE), then insert the fresh vector.
    conn.execute("DELETE FROM company_embeddings WHERE rowid = ?", (company_id,))
    conn.execute(
        "INSERT INTO company_embeddings (rowid, description_embedding) VALUES (?, ?)",
        (company_id, sqlite_vec.serialize_float32(embedding)),
    )


def mark_struck_off(conn: sqlite3.Connection, registration_number: str) -> None:
    """
    Mark a company as struck off.

    We keep the record and its embedding so other companies that referenced it
    as similar do not get broken results.  The struck_off flag lets the API
    filter them from recommendations.
    """
    conn.execute(
        "UPDATE companies SET struck_off = 1 WHERE registration_number = ?",
        (registration_number,),
    )


def get_company(conn: sqlite3.Connection, registration_number: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM companies WHERE registration_number = ? AND struck_off = 0",
        (registration_number,),
    ).fetchone()


def find_similar(
    conn: sqlite3.Connection,
    company_id: int,
    embedding: list[float],
    k: int = 5,
) -> list[sqlite3.Row]:
    """
    Return the k most similar active companies (excluding the query company itself).

    sqlite-vec performs cosine-distance nearest-neighbour search over the
    description_embedding column.  Results are ordered by ascending distance
    (most similar first).
    """
    rows = conn.execute(
        f"""
        SELECT c.registration_number,
               c.company_name,
               c.nature_of_business,
               c.state,
               c.industry,
               e.distance
        FROM   company_embeddings e
        JOIN   companies          c ON c.id = e.rowid
        WHERE  e.description_embedding MATCH ?
          AND  k = ?
          AND  c.struck_off = 0
          AND  c.id != ?
        ORDER  BY e.distance
        """,
        (sqlite_vec.serialize_float32(embedding), k + 1, company_id),
    ).fetchall()
    # The +1 guard handles the rare case where the query company itself appears
    return [r for r in rows if r["registration_number"] != ""][:k]


def company_count(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM companies WHERE struck_off = 0").fetchone()[0]
