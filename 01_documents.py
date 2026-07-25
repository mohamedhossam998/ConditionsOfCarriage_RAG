"""
01_documents.py
===============

File Purpose:
-------------
Module responsible for loading and extracting raw page text from PDF files
(e.g., ConditionsOfCarriage.pdf) while preserving document metadata.

RAG Pipeline Role:
------------------
Stage 1 of the RAG Pipeline (Document Ingestion).

Input:
------
Path to a PDF document (e.g., data/ConditionsOfCarriage.pdf).

Output:
-------
A list of dictionaries where each entry represents a single document page:
[
    {
        "page_number": 1,
        "raw_text": "...",
        "source_file": "ConditionsOfCarriage.pdf"
    },
    ...
]
"""

from pathlib import Path
from typing import Any, Dict, List, Union
import sys

from pypdf import PdfReader


def load_pdf_document(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Loads a PDF file and extracts raw page text with metadata.

    Args:
        file_path (Union[str, Path]): Absolute or relative path to the PDF document.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries containing page_number,
            raw_text, and source_file for each page.

    Raises:
        FileNotFoundError: If the specified PDF file does not exist.
        ValueError: If the file path is not a valid PDF or the document cannot be parsed.
    """
    path = Path(file_path)

    # 1. File existence validation
    if not path.exists():
        raise FileNotFoundError(f"Document not found at path: '{path.resolve()}'")

    # 2. File extension validation
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"File '{path.name}' is not a valid PDF file.")

    documents: List[Dict[str, Any]] = []

    try:
        reader = PdfReader(str(path))
        num_pages = len(reader.pages)

        if num_pages == 0:
            raise ValueError(f"PDF document '{path.name}' contains 0 pages.")

        for index, page in enumerate(reader.pages):
            page_number = index + 1
            extracted_text = page.extract_text() or ""

            document_page = {
                "page_number": page_number,
                "raw_text": extracted_text,
                "source_file": path.name,
            }
            documents.append(document_page)

    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError)):
            raise e
        raise ValueError(f"Failed to parse PDF document '{path.name}': {str(e)}") from e

    return documents


if __name__ == "__main__":
    # Test script execution for Milestone 1
    target_pdf = Path("data") / "ConditionsOfCarriage.pdf"

    print(f"Loading document: {target_pdf}...")
    try:
        loaded_pages = load_pdf_document(target_pdf)
        print(f"Successfully loaded {len(loaded_pages)} pages.\n")

        if loaded_pages:
            first_page = loaded_pages[0]
            print(f"--- Page {first_page['page_number']} Preview (Source: {first_page['source_file']}) ---")
            preview_text = first_page['raw_text'][:200].replace('\n', ' ')
            print(f"{preview_text}...\n")
            print("--- Milestone 1 Verification Complete ---")
    except Exception as error:
        print(f"Error during document loading: {error}", file=sys.stderr)
        sys.exit(1)
