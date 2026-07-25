"""
03_chunking.py
==============

File Purpose:
-------------
Module responsible for splitting preprocessed page text into word-window chunks
and constructing metadata records for vector indexing in the RAG pipeline.

RAG Pipeline Role:
------------------
Stage 3 of the RAG Pipeline (Document Chunking & Metadata Building).

Input:
------
List of preprocessed document page dictionaries from 02_preprocessing.py:
[
    {
        "page_number": 1,
        "raw_text": "...",
        "cleaned_text": "...",
        "source_file": "ConditionsOfCarriage.pdf"
    },
    ...
]

Output:
-------
List of chunk metadata dictionaries:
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
        "search_text": "..."
    },
    ...
]
"""

from importlib import import_module
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

# Import preprocessing function from Milestone 2
preprocess_module = import_module("02_preprocessing")
preprocess_text = preprocess_module.preprocess_text


def chunk_text(text: str, chunk_size: int = 60, overlap: int = 15) -> List[str]:
    """Splits text into overlapping word-window chunks.

    Args:
        text (str): Input text string to split into chunks.
        chunk_size (int): Target number of words per chunk (default 60). Must be > 0.
        overlap (int): Number of overlapping words between consecutive chunks (default 15).
            Must be >= 0 and < chunk_size.

    Returns:
        List[str]: List of word-window chunk strings.

    Raises:
        ValueError: If chunk_size <= 0, overlap < 0, or overlap >= chunk_size.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be non-negative, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be strictly less than chunk_size ({chunk_size})"
        )

    words = text.split()
    if not words:
        return []

    chunks: List[str] = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start += (chunk_size - overlap)

    return chunks


def build_chunks(
    documents: List[Dict[str, Any]],
    chunk_size: int = 60,
    overlap: int = 15,
    title: str = "Conditions of Carriage",
) -> List[Dict[str, Any]]:
    """Iterates over preprocessed document pages and generates chunk records with metadata.

    Args:
        documents (List[Dict[str, Any]]): Preprocessed document pages from 02_preprocessing.py.
        chunk_size (int): Target word count per chunk.
        overlap (int): Overlapping word count between consecutive chunks.
        title (str): Document title (default: 'Conditions of Carriage').

    Returns:
        List[Dict[str, Any]]: List of chunk metadata dictionaries.
    """
    chunk_records: List[Dict[str, Any]] = []

    for doc in documents:
        page_number = doc.get("page_number", 1)
        source_file = doc.get("source_file", "ConditionsOfCarriage.pdf")
        raw_text = doc.get("raw_text", "")
        document_id = f"page_{page_number}"

        text_chunks = chunk_text(raw_text, chunk_size=chunk_size, overlap=overlap)

        for chunk_index, chunk in enumerate(text_chunks):
            chunk_id = f"{document_id}_chunk_{chunk_index}"

            # Concatenate title and raw chunk text, then clean via preprocess_text
            search_input = f"{title} {chunk}"
            search_text = preprocess_text(search_input)

            record = {
                "chunk_id": chunk_id,
                "document_id": document_id,
                "page_number": page_number,
                "source_file": source_file,
                "title": title,
                "is_current": True,
                "chunk_index": chunk_index,
                "chunk_text": chunk,
                "search_text": search_text,
            }
            chunk_records.append(record)

    return chunk_records


if __name__ == "__main__":
    # Test script execution for Milestone 3
    documents_module = import_module("01_documents")
    target_pdf = Path("data") / "ConditionsOfCarriage.pdf"

    print(f"Loading document for chunking test: {target_pdf}...")
    try:
        raw_documents = documents_module.load_pdf_document(target_pdf)
        print(f"Loaded {len(raw_documents)} raw pages.")

        print("Preprocessing pages...")
        preprocessed_documents = preprocess_module.preprocess_documents(raw_documents)

        print("Generating chunks...")
        chunks = build_chunks(preprocessed_documents, chunk_size=60, overlap=15)
        print(f"Successfully generated {len(chunks)} chunks.\n")

        if chunks:
            first_chunk = chunks[0]
            print("--- First Chunk Metadata ---")
            print(f"chunk_id:    {first_chunk['chunk_id']}")
            print(f"document_id: {first_chunk['document_id']}")
            print(f"page_number: {first_chunk['page_number']}")
            print(f"source_file: {first_chunk['source_file']}")
            print(f"title:       {first_chunk['title']}")
            print(f"is_current:  {first_chunk['is_current']}")
            print(f"chunk_index: {first_chunk['chunk_index']}\n")

            print("--- First chunk_text Preview ---")
            chunk_preview = first_chunk['chunk_text'][:200].replace('\n', ' ')
            print(f"{chunk_preview}...\n")

            print("--- First search_text Preview ---")
            search_preview = first_chunk['search_text'][:200]
            print(f"{search_preview}...\n")

            print("--- Milestone 3 Verification Complete ---")

    except Exception as error:
        print(f"Error during chunking execution: {error}", file=sys.stderr)
        sys.exit(1)
