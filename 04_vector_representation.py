"""
04_vector_representation.py
===========================

File Purpose:
-------------
Module responsible for constructing in-memory retrieval resources, generating dense vector
embeddings via SentenceTransformer, computing BM25 lexical scores, and executing hybrid search
combining sparse lexical and dense semantic similarities.

RAG Pipeline Role:
------------------
Stage 4 of the RAG Pipeline (Embedding Generation & Hybrid Search).

Input:
------
List of chunk metadata dictionaries from 03_chunking.py.

Output:
-------
Top-K ranked chunk dictionaries with attached hybrid scores:
[
    {
        "chunk_id": "page_1_chunk_0",
        "document_id": "page_1",
        "page_number": 1,
        "source_file": "ConditionsOfCarriage.pdf",
        "title": "Conditions of Carriage",
        "is_current": True,
        "chunk_index": 0,
        "chunk_text": "...",
        "search_text": "...",
        "score": 0.8521
    },
    ...
]
"""

from importlib import import_module
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Import pipeline modules from Milestones 1, 2, and 3
documents_module = import_module("01_documents")
preprocessing_module = import_module("02_preprocessing")
chunking_module = import_module("03_chunking")

preprocess_text = preprocessing_module.preprocess_text

# Global Constants
ALPHA = 0.6
MODEL_NAME = "all-MiniLM-L6-v2"

# Load documents, preprocess, and build chunks for global pipeline initialization
_target_pdf = Path("data") / "ConditionsOfCarriage.pdf"
_raw_documents = documents_module.load_pdf_document(_target_pdf)
_preprocessed_documents = preprocessing_module.preprocess_documents(_raw_documents)
chunks: List[Dict[str, Any]] = chunking_module.build_chunks(_preprocessed_documents)

# Build in-memory retrieval resources
tokenized_chunks = [chunk["search_text"].split() for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)

model = SentenceTransformer(MODEL_NAME)
chunk_embeddings = model.encode(
    [chunk["search_text"] for chunk in chunks],
    convert_to_numpy=True,
    normalize_embeddings=True,
)


def min_max_normalize(scores: Any) -> np.ndarray:
    """Normalizes a 1D array of scores to the range [0.0, 1.0].

    Args:
        scores (Any): Array or list of numerical scores.

    Returns:
        np.ndarray: Min-max normalized scores array. Returns zeros array if min == max.
    """
    scores_arr = np.array(scores, dtype=float)
    if scores_arr.max() == scores_arr.min():
        return np.zeros_like(scores_arr)
    return (scores_arr - scores_arr.min()) / (scores_arr.max() - scores_arr.min())


def hybrid_search(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """Performs hybrid search combining BM25 lexical matching and dense vector similarity.

    Formula:
    hybrid_score = (1 - ALPHA) * normalized_bm25 + ALPHA * normalized_embedding

    Args:
        query (str): Natural language user question or query.
        k (int): Number of top relevant chunks to retrieve (default 4).

    Returns:
        List[Dict[str, Any]]: Top-K chunk dictionaries with attached 'score' attribute.
    """
    clean_query = preprocess_text(query)

    # 1. Lexical BM25 Scores
    bm25_scores = bm25.get_scores(clean_query.split())

    # 2. Dense Vector Embeddings Cosine Similarity
    query_embedding = model.encode(
        [clean_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embedding_scores = cosine_similarity(query_embedding, chunk_embeddings).flatten()

    # 3. Min-Max Normalization & Hybrid Score Calculation
    norm_bm25 = min_max_normalize(bm25_scores)
    norm_embedding = min_max_normalize(embedding_scores)

    hybrid_scores = ((1 - ALPHA) * norm_bm25) + (ALPHA * norm_embedding)

    # 4. Descending Rank Selection
    ranking = np.argsort(hybrid_scores)[::-1][:k]

    return [
        {**chunks[index], "score": float(hybrid_scores[index])}
        for index in ranking
    ]


if __name__ == "__main__":
    # Test script execution for Milestone 4
    test_query = "What baggage is allowed?"

    print("--- Milestone 4: Vector Representation & Hybrid Search Verification ---")
    print(f"Total Chunks Indexed: {len(chunks)}")
    print(f"Embedding Matrix Shape: {chunk_embeddings.shape}")
    print(f"Embedding Model Used: {MODEL_NAME}")
    print(f"Hybrid Search ALPHA (Vector Weight): {ALPHA}\n")

    print(f"Executing sample query: '{test_query}'...")
    results = hybrid_search(test_query, k=4)
    print(f"Retrieved Top {len(results)} chunks:\n")

    for rank, chunk in enumerate(results, start=1):
        print(f"Rank {rank}:")
        print(f"  chunk_id:    {chunk['chunk_id']}")
        print(f"  document_id: {chunk['document_id']}")
        print(f"  page_number: {chunk['page_number']}")
        print(f"  score:       {chunk['score']:.4f}")
        preview_text = chunk['chunk_text'][:150].replace('\n', ' ')
        print(f"  chunk_text:  {preview_text}...\n")

    print("--- Milestone 4 Verification Complete ---")
