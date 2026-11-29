"""
Company recommendation service.

Exposes a single endpoint:

    GET /companies/{registration_number}/similar?k=5

Returns the k companies most similar to the requested one, ordered by
semantic similarity of their business descriptions.

Usage
-----
    python service.py                   # starts on http://localhost:8000
    python service.py --port 9000       # custom port
    python service.py --host 0.0.0.0    # bind to all interfaces

The database must be populated first by running the consumer:
    python consumer.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

import database
import embedder


# ---------------------------------------------------------------------------
# API models
# ---------------------------------------------------------------------------

class CompanyCard(BaseModel):
    """
    The minimum data the portal needs to draw a 'Similar companies' card.
    Matches the mock in the README exactly.
    """
    registrationNumber: str
    companyName: str
    natureOfBusiness: str
    state: str | None = None
    industry: str | None = None


class SimilarCompaniesResponse(BaseModel):
    registrationNumber: str
    companyName: str
    similar: list[CompanyCard]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Company Recommendation Service",
    description="Returns companies similar to a given company based on their business description.",
    version="1.0.0",
)


@app.get(
    "/companies/{registration_number}/similar",
    response_model=list[CompanyCard],
    summary="Get similar companies",
    description=(
        "Return the k companies most similar to the requested one, "
        "ordered by semantic similarity of their business descriptions. "
        "Struck-off companies are excluded from results."
    ),
)
def get_similar_companies(
    registration_number: str,
    k: int = Query(default=5, ge=1, le=50, description="Number of similar companies to return"),
) -> list[CompanyCard]:
    conn = database.get_connection()
    try:
        # Look up the target company
        company = database.get_company(conn, registration_number)
        if company is None:
            raise HTTPException(
                status_code=404,
                detail=f"Company '{registration_number}' not found or has been struck off.",
            )

        # Build embedding for the query company's description
        description = embedder.build_description(
            company["nature_of_business"],
            company["industry"],
        )
        query_embedding = embedder.embed(description)

        # Find nearest neighbours
        similar_rows = database.find_similar(
            conn,
            company_id=company["id"],
            embedding=query_embedding,
            k=k,
        )

        return [
            CompanyCard(
                registrationNumber=row["registration_number"],
                companyName=row["company_name"],
                natureOfBusiness=row["nature_of_business"],
                state=row["state"],
                industry=row["industry"],
            )
            for row in similar_rows
        ]
    finally:
        conn.close()


@app.get("/health", summary="Health check")
def health() -> dict[str, str | int]:
    """Returns OK and the number of indexed companies."""
    conn = database.get_connection()
    try:
        count = database.company_count(conn)
        return {"status": "ok", "indexed_companies": count}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload (development only)")
    args = parser.parse_args()

    if not Path("data/companies.db").exists():
        print("Warning: database not found. Run 'python consumer.py' first.")

    uvicorn.run(
        "service:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
