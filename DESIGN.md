# Design Notes: Company Recommendation Service

## Decisions

### Infrastructure substitutions

The spec calls for RabbitMQ + Postgres/pgvector, managed by Docker.
Running Docker with Linux containers requires Hyper-V or WSL2, neither of which
is available on the development machine (Windows Server 2019 on EC2 m7i-flex).
I substituted equivalent components that run without infrastructure:

| Spec | Substitution | Semantic equivalence |
|------|-------------|----------------------|
| RabbitMQ consumer | Read `data/feed.jsonl` directly | Same at-least-once deduplication by `message_id`; same event-ordering by `updatedAt` |
| Postgres + pgvector | SQLite + sqlite-vec | Same cosine nearest-neighbour search; same SQL query pattern; swapping back requires only changing the connection and extension-load calls |

In production I would use Postgres + pgvector with an HNSW index (see *10× volume* below).

### Embedding model

**BAAI/bge-small-en-v1.5** via `fastembed` (384 dimensions, ~25 MB).

Reasons:
- Runs on CPU with no GPU requirement, as the spec asks
- Mentioned explicitly in the README as the model that powers the reference panel
- 384 dimensions is a good accuracy/cost balance for a business description task
- `fastembed` downloads and caches the model on first use; no manual setup needed

### What to embed

```python
text = f"{natureOfBusiness} | {industry}"
```

`natureOfBusiness` carries the fine-grained semantic signal (e.g., "last-mile parcel
delivery across Kuching" vs "wholesale frozen food distributor"). `industry` provides
a strong categorical anchor that the model can use to group similar business types.

`state` is intentionally excluded: the portal shows geographic information separately;
geographic proximity is not a good proxy for business similarity and would cluster
companies by location rather than by what they do.

### Deduplication and ordering

The feed provides at-least-once delivery — `feed.jsonl` contains 2518 lines for
~2000 companies (≈518 duplicates). Each line's SHA-256 is used as the `message_id`,
matching exactly what `producer/publish.py` sets on the AMQP message.

- **Deduplication**: a `processed_messages` table tracks every `message_id` seen.
  Any line whose `message_id` is already there is skipped immediately, before any
  embedding or DB write. The consumer is therefore **idempotent** — re-running it
  on the same feed is safe.
- **Ordering**: when two events arrive for the same company, we keep the one with
  the larger `updatedAt` value, regardless of feed order. This matches the
  registry team's note that *each event carries the time the change happened at
  the source*.

### Struck-off companies

`company-struck-off` events set a `struck_off = 1` flag on the company record.
Struck-off companies are excluded from similarity search results but their
embeddings are kept in the database — removing them would corrupt the vector
index and they may be reinstated later.

### API design

```
GET /companies/{registration_number}/similar?k=5
```

Returns a JSON array of `CompanyCard` objects, ordered by ascending cosine
distance (most similar first). This matches the portal's expected format for
drawing the "Similar companies" panel (cards with name, industry, state, and
business description).

A `GET /health` endpoint reports the number of indexed companies, useful for
monitoring whether the consumer has run.

The service embeds the query company on demand rather than caching its embedding
separately, keeping the code simple. At higher query rates, caching query
embeddings (or pre-computing them at ingest time and storing them in the
`companies` table) would reduce latency.

### Assumptions

- The portal always queries by `registrationNumber`; no fuzzy-name search is
  required for a first version.
- `k = 5` is a sensible default for a "Similar companies" panel; the API accepts
  any value from 1 to 50.
- Bad lines in the feed (5 unparseable JSON objects, 7 events with no
  `registrationNumber`) are logged and skipped — they appear to be intentional
  noise the spec says to handle gracefully ("we don't validate what they send").
- Companies with no `natureOfBusiness` in their event are skipped for embedding
  (the description field is what we embed, so an empty description would produce
  a meaningless vector). Their `message_id` is still marked processed so they
  are not retried on the next run.

---

## What I would change to handle 10× the volume

**Switch to Postgres + pgvector with HNSW index.**

SQLite + sqlite-vec uses exact (brute-force) nearest-neighbour search. At 2,000
companies the latency is negligible (<5 ms). At 20,000 companies it starts to
feel the O(n) cost. Postgres + pgvector supports HNSW indexing, which gives
sub-linear ANN search at the cost of a small recall trade-off:

```sql
CREATE INDEX ON company_embeddings USING hnsw (description_embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);
```

**Proper RabbitMQ consumer with prefetch and ack.**

The current approach reads the whole file in memory. A proper consumer would:
- Set `prefetch_count = batch_size` to control memory pressure
- Acknowledge only after the DB write succeeds (not before) to avoid data loss
  on crash
- Use a dead-letter queue for messages that fail embedding (e.g., text too long)

**Batch embedding at ingest.**

The consumer already batches embed calls (batch_size=32). At 10× volume, a
dedicated embedding worker pool (one per CPU core) with an async queue would
keep the RabbitMQ consumer from blocking on the CPU-bound embed call.

**Caching hot queries.**

A simple LRU cache over `(registration_number, k)` → results with a short TTL
(30 s) would absorb repeated portal page loads for popular companies.

---

## What is left

- **v2 prompt / improved embedding text**: the current description concatenates
  `natureOfBusiness | industry`. Adding `state` as a secondary signal (but with
  lower weight) might improve results for geographically clustered industries
  (e.g., palm oil estates are mostly in Sabah/Sarawak).
- **Monitoring**: no metrics are exposed. A production deployment would add
  Prometheus counters for ingest rate, embedding latency, and query p99.
- **Tests**: the `test_*.py` files in the repository are stubs. Unit tests for
  the deduplication logic and the similarity endpoint (using an in-memory
  SQLite database) would be the first thing to add.
- **Stuck-off re-index**: if a struck-off company is later reinstated, the
  consumer would correctly upsert it again (the struck_off flag is cleared in
  `upsert_company`), but the embedding might be stale if the description changed
  during the struck-off period.

---

*Tools used: Python 3.13, FastAPI, sqlite-vec, fastembed (BAAI/bge-small-en-v1.5).
AI assistance: Kiro (code generation and iteration); all code reviewed and
understood by the author.*
