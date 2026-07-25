"""
06_retrieve_context.py
======================

File Purpose:
-------------
Module responsible for performing vector similarity search against the persistent ChromaDB collection
to retrieve the top matching context chunks for a given natural language query.

RAG Pipeline Role:
------------------
Stage 6 of the RAG Pipeline (Context Retrieval Layer).

Input:
------
Natural language user query string (e.g., "What baggage is allowed?") and top-K parameter.

Output:
-------
List of retrieved chunk dictionaries from ChromaDB populated with metadata and similarity scores:
[
    {
        "chunk_id": "page_14_chunk_0",
        "document_id": "page_14",
        "page_number": 14,
        "source_file": "ConditionsOfCarriage.pdf",
        "title": "Conditions of Carriage",
        "is_current": True,
        "chunk_index": 0,
        "chunk_text": "...",
        "search_text": "...",
        "score": 0.7335
    },
    ...
]
"""
from chromadb.errors import NotFoundError
from importlib import import_module
from pathlib import Path
import sys
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings

# Import modules from previous milestones
preprocessing_module = import_module("02_preprocessing")
vectors_module = import_module("04_vector_representation")
chroma_module = import_module("05_create_chroma_store")

preprocess_text = preprocessing_module.preprocess_text
model = vectors_module.model

DB_PATH = chroma_module.DB_PATH
COLLECTION_NAME = chroma_module.COLLECTION_NAME

# Initialize persistent ChromaDB client & load existing collection
client = chromadb.PersistentClient(
    path=str(DB_PATH),
    settings=Settings(anonymized_telemetry=False),
)

try:
    collection = client.get_collection(COLLECTION_NAME)
except NotFoundError:
    print("Chroma collection not found. Creating vector store...")
    chroma_module.create_vector_store()
    collection = client.get_collection(COLLECTION_NAME)


def retrieve_context(query: str, k: int = 4) -> List[Dict[str, Any]]:
    """Retrieves top matching context chunks from ChromaDB for a given query.

    Args:
        query (str): User question or query string.
        k (int): Number of top matching chunks to retrieve (default 4).

    Returns:
        List[Dict[str, Any]]: Top-K chunk records with metadata and similarity scores.
    """
    # 1. Preprocess query text
    clean_query = preprocess_text(query)
    if not clean_query:
        return []

    # 2. Encode query using SentenceTransformer model
    query_embedding = model.encode(
        [clean_query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    # 3. Query ChromaDB collection with explicit includes
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved_chunks: List[Dict[str, Any]] = []

    if not results or not results.get("ids") or not results["ids"][0]:
        return []

    ids = results["ids"][0]
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    # 4. Map ChromaDB results back into structured chunk dictionaries
    for index in range(len(ids)):
        meta = metadatas[index] if index < len(metadatas) else {}
        doc = documents[index] if index < len(documents) else ""
        dist = distances[index] if index < len(distances) else 0.0

        # Convert cosine distance to similarity score clamped to [0.0, 1.0]
        print(f"Distance = {dist}")
        similarity = max(0.0, min(1.0, 1.0 - float(dist)))

        chunk_record = {
            "chunk_id": meta.get("chunk_id", ids[index]),
            "document_id": meta.get("document_id", ""),
            "page_number": int(meta.get("page_number", 1)),
            "source_file": meta.get("source_file", "ConditionsOfCarriage.pdf"),
            "title": meta.get("title", "Conditions of Carriage"),
            "is_current": meta.get("is_current"),
            "chunk_index": int(meta.get("chunk_index", 0)),
            "chunk_text": doc,
            "search_text": meta.get("search_text", ""),
            "score": round(similarity, 4),
            "distance": round(float(dist), 4),
        }
        retrieved_chunks.append(chunk_record)

    return retrieved_chunks


if __name__ == "__main__":
    # Test script execution for Milestone 6
    test_query = "What baggage is allowed?"

    print("--- Milestone 6: Context Retrieval Layer Verification (Updated) ---")
    print(f"Chroma Database Path: {DB_PATH.resolve()}")
    print(f"Collection Name:      {COLLECTION_NAME}")
    print(f"Total Database Items: {collection.count()}\n")

    print(f"Executing retrieval query: '{test_query}'...")
    results = retrieve_context(test_query, k=4)
    print(f"Successfully retrieved {len(results)} chunks from ChromaDB:\n")

    for rank, chunk in enumerate(results, start=1):
        print(f"Rank {rank}:")
        print(f"  chunk_id:    {chunk['chunk_id']}")
        print(f"  document_id: {chunk['document_id']}")
        print(f"  page_number: {chunk['page_number']}")
        print(f"  source_file: {chunk['source_file']}")
        print(f"  is_current:  {chunk['is_current']} (type: {type(chunk['is_current']).__name__})")
        print(f"  score:       {chunk['score']:.4f}")
        preview_text = chunk['chunk_text'][:150].replace('\n', ' ')
        print(f"  chunk_text:  {preview_text}...\n")

    print("--- Milestone 6 Improvements Verification Complete ---")
