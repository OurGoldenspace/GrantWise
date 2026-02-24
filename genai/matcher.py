"""
matcher.py — RAG matching pipeline for GrantWise Atlantic
Ollama (local LLM) version — optimized for CPU speed.
"""

import requests
from typing import List, Dict, Tuple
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
        "options": {"temperature": 0.3, "num_predict": 600}
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=300)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.ConnectionError:
        raise ConnectionError("Cannot connect to Ollama. Make sure it is running.")
    except requests.exceptions.ReadTimeout:
        raise TimeoutError(
            "Ollama timed out. Your CPU may be slow — try: ollama pull llama3.2:1b"
        )


def build_query_string(profile: Dict) -> str:
    """Convert intake answers into a rich query string for embedding."""
    parts = []
    if profile.get('description'):
        parts.append(profile['description'])
    if profile.get('funding_purpose'):
        parts.append(f"Funding for: {profile['funding_purpose']}")
    if profile.get('business_age'):
        parts.append(f"Business age: {profile['business_age']}")
    if profile.get('employee_count'):
        parts.append(f"Employees: {profile['employee_count']}")
    if profile.get('sector'):
        parts.append(f"Sector: {profile['sector']}")
    return '. '.join(parts)


def deduplicate_by_program(chunks: List[Dict], top_n: int = 5) -> List[Dict]:
    """Keep the most relevant chunk per program, return top_n programs."""
    seen = {}
    for chunk in chunks:
        name = chunk['metadata']['program_name']
        if name not in seen or chunk['relevance'] > seen[name]['relevance']:
            seen[name] = chunk
    ranked = sorted(seen.values(), key=lambda x: x['relevance'], reverse=True)
    return ranked[:top_n]


def build_context_string(chunks: List[Dict]) -> str:
    """Format top chunks into a concise context block."""
    sections = []
    for i, chunk in enumerate(chunks):
        m = chunk['metadata']
        # Keep context tight — first 300 words of each chunk only
        text_preview = ' '.join(chunk['text'].split()[:300])
        sections.append(
            f"[SOURCE {i+1}: {m['program_name']} | {m['funder']} | {m['province']}]\n"
            f"{text_preview}"
        )
    return "\n\n".join(sections)


def generate_recommendations(profile: Dict, context: str) -> str:
    """Use Ollama to generate concise funding recommendations."""
    province_label = {
        'NB':  'New Brunswick',
        'NS':  'Nova Scotia',
        'PEI': 'Prince Edward Island',
        'NL':  'Newfoundland and Labrador',
    }.get(profile.get('province', ''), 'Atlantic Canada')

    system_prompt = (
        "You are GrantWise, a funding advisor for Atlantic Canadian small businesses. "
        "Only recommend programs from the provided sources. Never invent eligibility rules. "
        "Be concise, warm, and practical."
    )

    user_prompt = (
        f"Business: {profile.get('description', '')}\n"
        f"Province: {province_label}\n"
        f"Purpose: {profile.get('funding_purpose', '')}\n"
        f"In business: {profile.get('business_age', '')}\n"
        f"Employees: {profile.get('employee_count', '')}\n\n"
        f"Sources:\n{context}\n\n"
        f"List the top 3 matching programs from the sources. For each:\n"
        f"**[Program Name]**\n"
        f"- Funder:\n"
        f"- Type: grant/loan/contribution\n"
        f"- Why it fits: (1 sentence)\n"
        f"- Key eligibility: (1 sentence)\n"
        f"- Next step: (1 sentence)\n\n"
        f"Only use programs from the sources above. Be concise."
    )

    return ollama_generate(user_prompt, system=system_prompt)


def run_matching_pipeline(profile: Dict) -> Tuple[str, List[Dict]]:
    """Full RAG pipeline: profile -> embed -> search -> generate."""
    query = build_query_string(profile)
    model = SentenceTransformer(MODEL_NAME)

    raw_chunks = similarity_search(
        query           = query,
        province_filter = profile.get('province'),
        n_results       = 15,
        model           = model
    )

    top_chunks = deduplicate_by_program(raw_chunks, top_n=5)

    if not top_chunks:
        return (
            "No strong matches found. Contact ACOA at 1-888-576-4444 for free guidance.",
            []
        )

    context         = build_context_string(top_chunks)
    recommendations = generate_recommendations(profile, context)
    return recommendations, top_chunks


# ── Test ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    test_profile = {
        'description':     "Small seafood processing operation in rural New Brunswick, 6 employees, want to buy refrigeration equipment and export to US market, operating 4 years.",
        'province':        'NB',
        'funding_purpose': 'Equipment purchase and export development',
        'business_age':    '3+ years',
        'employee_count':  '5-19 employees',
        'designations':    [],
        'sector':          'Food processing',
    }

    print("\n🚀 GrantWise Atlantic — Matching Pipeline Test\n")
    print(f"Province: {test_profile['province']}")
    print("="*60)
    print("⏳ Generating recommendations (may take 1-3 min on CPU)...\n")

    recommendations, chunks = run_matching_pipeline(test_profile)

    print("📋 RETRIEVED PROGRAMS:")
    for i, chunk in enumerate(chunks):
        print(f"  {i+1}. {chunk['metadata']['program_name']} (relevance: {chunk['relevance']})")

    print("\n🤖 AI RECOMMENDATIONS:\n")
    print(recommendations)
    print("\n✅ Pipeline working!")