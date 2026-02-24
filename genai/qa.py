"""
qa.py — Conversational follow-up Q&A for GrantWise Atlantic
Answers follow-up questions grounded in retrieved program documents.
"""

import requests
from typing import List, Dict
from sentence_transformers import SentenceTransformer

from embeddings.embed import similarity_search, MODEL_NAME

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"


def ollama_generate(prompt: str, system: str = "") -> str:
    """Call local Ollama API and return generated text."""
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 500}
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=120)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.ConnectionError:
        raise ConnectionError(
            "Cannot connect to Ollama. Make sure it is running.\n"
            "Start it with: ollama serve"
        )


def answer_followup(
    question: str,
    profile: Dict,
    conversation_history: List[Dict],
    model: SentenceTransformer = None
) -> str:
    """
    Answer a follow-up question grounded in retrieved documents.

    Args:
        question:             The user's follow-up question
        profile:              Business intake profile (for context)
        conversation_history: List of prior messages
        model:                Sentence transformer model

    Returns:
        Answer string grounded in program documents
    """
    if model is None:
        model = SentenceTransformer(MODEL_NAME)

    # Retrieve relevant chunks for this specific question
    chunks = similarity_search(
        query           = question,
        province_filter = profile.get('province'),
        n_results       = 6,
        model           = model
    )

    # Build context from top 4 chunks
    context_parts = []
    for i, chunk in enumerate(chunks[:4]):
        m = chunk['metadata']
        context_parts.append(
            f"[SOURCE {i+1}: {m['program_name']}]\n{chunk['text']}"
        )
    context = "\n\n".join(context_parts)

    # Build conversation history string
    history_str = ""
    for msg in conversation_history[-6:]:
        role = "User" if msg["role"] == "user" else "GrantWise"
        history_str += f"{role}: {msg['content']}\n\n"

    system_prompt = """You are GrantWise, a trusted funding advisor for Atlantic Canadian small businesses.
Answer the user's follow-up question based ONLY on the source documents provided.
Rules:
- If the answer is not in the sources, say so honestly
- Never invent eligibility rules or funding amounts
- Be specific and practical
- Keep answers concise — 2-4 sentences unless a list is needed
- Always suggest contacting the funder directly for definitive answers"""

    user_prompt = f"""Previous conversation:
{history_str}

New question: {question}

Relevant program information:
{context}

Answer the question based only on the sources above."""

    return ollama_generate(user_prompt, system=system_prompt)


# ── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    test_profile = {
        'province':    'NB',
        'description': 'Seafood processing company, 6 employees, New Brunswick'
    }

    test_questions = [
        "Can I apply if I have already started purchasing the equipment?",
        "What is the difference between a grant and a repayable contribution?",
        "Do I need a business plan to apply?",
    ]

    model   = SentenceTransformer(MODEL_NAME)
    history = []

    print("\n🤖 GrantWise Q&A Test\n" + "="*50)

    for question in test_questions:
        print(f"\n❓ {question}")
        print("⏳ Thinking...")
        answer = answer_followup(
            question             = question,
            profile              = test_profile,
            conversation_history = history,
            model                = model
        )
        print(f"💬 {answer}")
        history.append({"role": "user",      "content": question})
        history.append({"role": "assistant", "content": answer})

    print("\n✅ Q&A chain working!")