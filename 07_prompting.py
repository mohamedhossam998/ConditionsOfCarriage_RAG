"""
07_prompting.py
===============

File Purpose:
-------------
Module responsible for constructing grounded RAG prompts and generating answers via the
OpenRouter OpenAI-compatible Chat Completions API.

RAG Pipeline Role:
------------------
Stage 7 of the RAG Pipeline (Prompt Construction & Answer Generation).

Input:
------
User query string and top-K parameter.

Output:
-------
Dictionary containing question, generated answer, and source chunk records:
{
    "question": "What baggage is allowed?",
    "answer": "...",
    "sources": [...]
}
"""

from importlib import import_module
import os

from dotenv import load_dotenv
import requests

# Load environment variables from .env file
load_dotenv(override=True)


# Import context retrieval function from Milestone 6
retrieve_module = import_module("06_retrieve_context")
retrieve_context = retrieve_module.retrieve_context

# Global Constants
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "openai/gpt-oss-20b:free"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

SYSTEM_PROMPT = """You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer cannot be found in the context, reply exactly:

'I couldn't find the answer in the provided document.'

Do not use outside knowledge.
Do not hallucinate."""


def build_prompt(question: str, retrieved_chunks: list) -> str:
    """Constructs the user prompt containing formatted context blocks and the user question.

    Args:
        question (str): User policy question.
        retrieved_chunks (list): List of retrieved chunk records from 06_retrieve_context.py.

    Returns:
        str: Formatted user prompt string containing Context, Question, and Answer header.
    """
    context_blocks = []
    for chunk in retrieved_chunks:
        page_num = chunk.get("page_number", "N/A")
        chunk_id = chunk.get("chunk_id", "N/A")
        chunk_text = chunk.get("chunk_text", "").strip()

        block = f"Page: {page_num}\nChunk: {chunk_id}\nText:\n{chunk_text}"
        context_blocks.append(block)

    formatted_context = "\n\n".join(context_blocks) if context_blocks else "No relevant context found."

    user_prompt = f"""Context
-------
{formatted_context}

Question
--------
{question}

Answer
------"""
    return user_prompt


def generate_answer(question: str, k: int = 4) -> dict:
    """Retrieves relevant context chunks, builds user prompt, and generates an answer via OpenRouter API.

    Args:
        question (str): User question string.
        k (int): Number of context chunks to retrieve (default 4).

    Returns:
        dict: Dictionary containing question, answer, and sources.

    Raises:
        RuntimeError: If OPENROUTER_API_KEY is missing, network error occurs, or API response is invalid.
    """
    api_key = os.getenv("OPENROUTER_API_KEY") or OPENROUTER_API_KEY

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY environment variable is missing. "
            "Please create a .env file containing:\n\nOPENROUTER_API_KEY=your_key_here\n"
        )

    # 1. Retrieve context chunks from Milestone 6
    retrieved_chunks = retrieve_context(question, k=k)

    # 2. Build user prompt
    user_prompt = build_prompt(question, retrieved_chunks)

    # 3. OpenRouter API Request Setup
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "Conditions of Carriage RAG",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        "temperature": 0,
    }

    

        # 4. Execute HTTP POST request to OpenRouter API
    try:
        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=30,
        )

        

    except requests.RequestException as exc:
        raise RuntimeError(
            f"Network error connecting to OpenRouter API: {str(exc)}"
        ) from exc

    if response.status_code != 200:
        raise RuntimeError(
            f"OpenRouter API returned error status {response.status_code}: {response.text}"
        )

    try:
        response_data = response.json()
        llm_answer = response_data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError) as exc:
        raise RuntimeError(
            f"Invalid API response format from OpenRouter: {response.text}"
        ) from exc

    return {
        "question": question,
        "answer": llm_answer,
        "sources": retrieved_chunks,
    }


if __name__ == "__main__":
    # Test script execution for Milestone 7
    test_question = "What baggage is allowed?"

    print("--- Milestone 7: Prompt Construction & OpenRouter Verification ---")
    print(f"Target OpenRouter URL: {OPENROUTER_URL}")
    print(f"Target Model Name: {MODEL_NAME}")
    print(f"API Key Configured: {bool(os.getenv('OPENROUTER_API_KEY'))}\n")

    print(f"Executing Question: '{test_question}'...")

    try:
        result = generate_answer(test_question, k=4)

        print("\n--- Question ---")
        print(result["question"])

        print("\n--- Generated Answer ---")
        print(result["answer"])

        print("\n--- Retrieved Sources ---")
        for rank, src in enumerate(result["sources"], start=1):
            print(
                f"Source {rank}: Page {src['page_number']} | "
                f"Chunk ID: {src['chunk_id']} | "
                f"Score: {src['score']}"
            )

        print("\n--- Milestone 7 Verification Complete ---")

    except RuntimeError as err:
        print(f"\n[Runtime Error]:\n{err}")