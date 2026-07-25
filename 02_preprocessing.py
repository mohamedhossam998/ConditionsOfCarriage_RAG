"""
02_preprocessing.py
===================

File Purpose:
-------------
Module responsible for cleaning and normalizing raw text extracted from PDF pages
(e.g., ConditionsOfCarriage.pdf) using NLP techniques while preserving document metadata.

RAG Pipeline Role:
------------------
Stage 2 of the RAG Pipeline (Text Preprocessing & Cleaning).

Input:
------
A list of page dictionaries produced by 01_documents.py:
[
    {
        "page_number": 1,
        "raw_text": "...",
        "source_file": "ConditionsOfCarriage.pdf"
    },
    ...
]

Output:
-------
The same list of dictionaries with an added "cleaned_text" field:
[
    {
        "page_number": 1,
        "raw_text": "...",
        "cleaned_text": "...",
        "source_file": "ConditionsOfCarriage.pdf"
    },
    ...
]
"""

from importlib import import_module
from pathlib import Path
import re
import string
import sys
from typing import Any, Dict, List, Set, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Global NLP structures initialized defensively
lemmatizer = WordNetLemmatizer()
translator = str.maketrans("", "", string.punctuation)

protected_negation_words: Set[str] = {"no", "not", "nor", "never"}

fallback_lemma_map: Dict[Tuple[str, str], str] = {
    ("dropping", "v"): "drop",
    ("dropped", "v"): "drop",
    ("withdrawing", "v"): "withdraw",
    ("withdrawn", "v"): "withdraw",
    ("running", "v"): "run",
    ("classes", "v"): "class",
    ("studies", "v"): "study",
}

# Defensive loading of NLTK stop_words
try:
    stop_words: Set[str] = set(stopwords.words("english"))
except (LookupError, AttributeError):
    stop_words = {
        "the", "is", "and", "a", "an", "of", "to", "in", "for", "with", "on",
        "at", "by", "from", "up", "about", "into", "over", "after", "or"
    }


def safe_word_tokenize(text: str) -> List[str]:
    """Tokenizes input text into words using NLTK with a regex fallback.

    Args:
        text (str): Input text string.

    Returns:
        List[str]: List of word tokens.
    """
    try:
        return word_tokenize(text)
    except LookupError:
        # Fallback tokenization regex matching alphanumeric words
        return re.findall(r"\b\w+\b", text)


def safe_lemmatize(token: str, pos: str = "v") -> str:
    """Lemmatizes a single token using WordNetLemmatizer with a rule-based fallback.

    Args:
        token (str): Word token to lemmatize.
        pos (str): Part-of-speech tag for WordNet (default is 'v' for verb).

    Returns:
        str: Lemmatized token.
    """
    token_lower = token.lower()

    try:
        return lemmatizer.lemmatize(token_lower, pos=pos)
    except LookupError:
        pass

    if (token_lower, pos) in fallback_lemma_map:
        return fallback_lemma_map[(token_lower, pos)]
    if token_lower.endswith("ing") and len(token_lower) > 4:
        base = token_lower[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if token_lower.endswith("ed") and len(token_lower) > 3:
        return token_lower[:-2]
    if token_lower.endswith("s") and not token_lower.endswith("ss") and len(token_lower) > 3:
        return token_lower[:-1]
    return token_lower


def preprocess_text(text: str) -> str:
    """Cleans and normalizes raw text string using NLP techniques.

    Pipeline Steps:
    1. Lowercase conversion
    2. URL removal (http/www)
    3. Punctuation removal
    4. Whitespace normalization
    5. NLTK tokenization (with regex fallback)
    6. Stopword removal (preserving protected negation words)
    7. Verb lemmatization (with fallback mapping)

    Args:
        text (str): Raw input text string.

    Returns:
        str: Cleaned and normalized text string.
    """
    if not text:
        return ""

    # 1. Lowercase conversion
    text_lower = text.lower()

    # 2. URL removal
    text_no_url = re.sub(r"http\S+|www\.\S+", "", text_lower)

    # 3. Punctuation removal
    text_no_punct = text_no_url.translate(translator)

    # 4. Whitespace normalization
    text_normalized = re.sub(r"\s+", " ", text_no_punct).strip()

    # 5. Tokenization
    tokens = safe_word_tokenize(text_normalized)

    # 6. Stopword removal preserving protected negations
    filtered_tokens = [
        token
        for token in tokens
        if token not in stop_words or token in protected_negation_words
    ]

    # 7. Verb lemmatization
    lemmatized_tokens = [safe_lemmatize(token, pos="v") for token in filtered_tokens]

    return " ".join(lemmatized_tokens)


def preprocess_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Applies text preprocessing to a list of page document dictionaries.

    Args:
        documents (List[Dict[str, Any]]): Output list from 01_documents.py.

    Returns:
        List[Dict[str, Any]]: Document dictionaries updated with 'cleaned_text'.
    """
    processed_docs: List[Dict[str, Any]] = []

    for doc in documents:
        cleaned = preprocess_text(doc.get("raw_text", ""))
        updated_doc = {
            "page_number": doc.get("page_number"),
            "raw_text": doc.get("raw_text", ""),
            "cleaned_text": cleaned,
            "source_file": doc.get("source_file", ""),
        }
        processed_docs.append(updated_doc)

    return processed_docs


if __name__ == "__main__":
    # Test script execution for Milestone 2
    documents_module = import_module("01_documents")
    target_pdf = Path("data") / "ConditionsOfCarriage.pdf"

    print(f"Loading document for preprocessing test: {target_pdf}...")
    try:
        raw_documents = documents_module.load_pdf_document(target_pdf)
        print(f"Loaded {len(raw_documents)} raw pages.")

        print("Preprocessing pages...")
        cleaned_documents = preprocess_documents(raw_documents)
        print(f"Successfully preprocessed {len(cleaned_documents)} pages.\n")

        if cleaned_documents:
            first_doc = cleaned_documents[0]
            print(f"--- Page {first_doc['page_number']} Before Preprocessing (raw_text preview) ---")
            raw_preview = first_doc['raw_text'][:200].replace('\n', ' ')
            print(f"{raw_preview}...\n")

            print(f"--- Page {first_doc['page_number']} After Preprocessing (cleaned_text preview) ---")
            cleaned_preview = first_doc['cleaned_text'][:200]
            print(f"{cleaned_preview}...\n")

            print("--- Milestone 2 Verification Complete ---")

    except Exception as error:
        print(f"Error during preprocessing execution: {error}", file=sys.stderr)
        sys.exit(1)
