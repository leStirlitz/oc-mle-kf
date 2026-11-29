"""
Embedding wrapper using fastembed with BAAI/bge-small-en-v1.5.

This model runs entirely on CPU (no GPU required), produces 384-dimensional
vectors, and is small enough (~25 MB) to download and cache on first use.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastembed import TextEmbedding

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def _get_model() -> "TextEmbedding":
    """Load the model once and cache it in memory for the process lifetime."""
    from fastembed import TextEmbedding  # deferred to avoid slow import at module load
    print(f"Loading embedding model '{MODEL_NAME}' (downloads on first use)...")
    return TextEmbedding(model_name=MODEL_NAME)


def build_description(
    nature_of_business: str,
    industry: str | None,
    state: str | None = None,
) -> str:
    """
    Build the text to embed for a company.

    We embed the business description plus the industry label.  The industry
    label gives the model a strong categorical anchor (e.g. 'Retail', 'F&B'),
    while the nature_of_business provides the fine-grained semantic signal
    (e.g. 'wholesale frozen food distributor' vs 'retail of textiles').

    State is intentionally excluded: geographic proximity is not a similarity
    signal for business-type matching, and including it would cluster companies
    by location rather than by what they do.
    """
    parts = [nature_of_business.strip()]
    if industry:
        parts.append(industry.strip())
    return " | ".join(parts)


def embed(text: str) -> list[float]:
    """Return a 384-dimensional embedding for a single text string."""
    model = _get_model()
    # fastembed.TextEmbedding.embed() returns a generator of numpy arrays
    vectors = list(model.embed([text]))
    return vectors[0].tolist()


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts in a single batch (more efficient than one-by-one)."""
    if not texts:
        return []
    model = _get_model()
    return [v.tolist() for v in model.embed(texts)]
