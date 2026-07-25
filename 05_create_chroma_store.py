"""
05_create_chroma_store.py
=========================

File Purpose:
-------------
Module responsible for initializing ChromaDB, creating persistent collections,
and inserting embedded text chunks with metadata into the vector database.

RAG Pipeline Role:
------------------
Stage 5 of the RAG Pipeline (Vector Database Storage & Indexing).

Input:
------
In-memory chunks and embeddings output from 04_vector_representation.py.

Output:
-------
A populated persistent ChromaDB collection stored on disk inside chroma_db/.
"""

from importlib import import_module
from pathlib import Path
import sys
from typing import Any, Dict

import chromadb
from chromadb.config import Settings

# Import vector representation module from Milestone 4
vectors = import_module("04_vector_representation")

# Database Constants
DB_PATH = Path("chroma_db")
COLLECTION_NAME = "conditions_of_carriage"


def create_vector_store() -> chromadb.Collection:
    """Initializes persistent ChromaDB client and populates collection with chunk embeddings and metadata.

    Returns:
        chromadb.Collection: The populated Chroma collection instance.
    """
    # 1. Initialize persistent ChromaDB client with telemetry disabled
    client = chromadb.PersistentClient(
        path=str(DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )

    # 2. Create or get collection
    collection = client.get_or_create_collection(COLLECTION_NAME)

    # 3. Batch upsert documents, embeddings, and metadata into ChromaDB
    collection.upsert(
        ids=[chunk["chunk_id"] for chunk in vectors.chunks],
        documents=[chunk["chunk_text"] for chunk in vectors.chunks],
        metadatas=[
            {
                "chunk_id": str(chunk["chunk_id"]),
                "document_id": str(chunk["document_id"]),
                "page_number": int(chunk["page_number"]),
                "source_file": str(chunk["source_file"]),
                "title": str(chunk["title"]),
                "is_current": bool(chunk["is_current"]),
                "chunk_index": int(chunk["chunk_index"]),
                "search_text": str(chunk["search_text"]),
            }
            for chunk in vectors.chunks
        ],
        embeddings=vectors.chunk_embeddings.tolist(),
    )

    return collection


if __name__ == "__main__":
    # Test script execution for Milestone 5
    print("--- Milestone 5: Chroma Vector Database Creation Verification ---")
    print(f"Target Database Path: {DB_PATH.resolve()}")

    try:
        collection = create_vector_store()
        total_vectors = collection.count()

        print(f"Collection Name:       {collection.name}")
        print(f"Total Vectors Stored:  {total_vectors}\n")

        # Sample verification retrieval
        sample_data = collection.get(limit=1)

        if sample_data and sample_data.get("metadatas"):
            print("--- Sample Metadata Record ---")
            sample_metadata = sample_data["metadatas"][0]
            for key, value in sample_metadata.items():
                if key == "search_text":
                    print(f"  {key}: {value[:100]}...")
                else:
                    print(f"  {key}: {value} (type: {type(value).__name__})")
            print()

        if sample_data and sample_data.get("documents"):
            print("--- Sample Document Preview ---")
            sample_doc = sample_data["documents"][0][:150].replace("\n", " ")
            print(f"  {sample_doc}...\n")

        print("--- Milestone 5 Improvement & Verification Complete ---")

    except Exception as error:
        print(f"Error during ChromaDB store creation: {error}", file=sys.stderr)
        sys.exit(1)
