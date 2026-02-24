"""
chunker.py — Text cleaning and chunking pipeline for GrantWise Atlantic
Splits program documents into overlapping chunks for embedding and retrieval.
"""

import re
from typing import List, Dict


def clean_text(text: str) -> str:
    """
    Remove noise from scraped or extracted text.
    """
    # Remove excessive whitespace and newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' {2,}', ' ', text)

    # Remove common web/PDF artifacts
    text = re.sub(r'http\S+', '', text)          # URLs
    text = re.sub(r'\|', ' ', text)              # Table pipe chars
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)  # Non-ASCII

    # Strip leading/trailing whitespace
    text = text.strip()

    return text


def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences without breaking mid-sentence.
    Simple rule-based splitter — good enough for government documents.
    """
    # Split on period/exclamation/question followed by space and capital
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    # Filter out very short fragments
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    return sentences


def chunk_text(
    text: str,
    chunk_size: int = 400,
    overlap: int = 50,
    metadata: Dict = None
) -> List[Dict]:
    """
    Split cleaned text into overlapping chunks with metadata attached.

    Args:
        text:       The full document text
        chunk_size: Target chunk size in words
        overlap:    Number of words to overlap between chunks
        metadata:   Dict of program info to attach to every chunk

    Returns:
        List of dicts, each with 'text', 'chunk_index', and metadata fields
    """
    if metadata is None:
        metadata = {}

    text = clean_text(text)
    words = text.split()

    if len(words) == 0:
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk_text_str = ' '.join(chunk_words)

        # Only keep chunks with meaningful content
        if len(chunk_words) > 30:
            chunk = {
                'text': chunk_text_str,
                'chunk_index': chunk_index,
                'word_count': len(chunk_words),
                **metadata  # program_name, province, category, source_url, etc.
            }
            chunks.append(chunk)
            chunk_index += 1

        # Move forward by chunk_size minus overlap
        start += chunk_size - overlap

        # Avoid infinite loop on very short texts
        if end >= len(words):
            break

    return chunks


def chunk_document(document: Dict) -> List[Dict]:
    """
    Convenience wrapper — takes a document dict and returns chunks.

    Expected document dict keys:
        text          — full document text
        program_name  — e.g. "ACOA Business Development Program"
        province      — "NB", "NS", "PEI", "NL", or "ALL" for federal
        category      — "grant", "loan", "contribution", "advisory"
        funder        — e.g. "Atlantic Canada Opportunities Agency"
        source_url    — original URL or file path
    """
    required_keys = ['text', 'program_name', 'province', 'funder', 'source_url']
    for key in required_keys:
        if key not in document:
            raise ValueError(f"Document missing required key: '{key}'")

    metadata = {
        'program_name': document['program_name'],
        'province':     document['province'],
        'category':     document.get('category', 'unknown'),
        'funder':       document['funder'],
        'source_url':   document['source_url'],
    }

    return chunk_text(
        text=document['text'],
        chunk_size=400,
        overlap=50,
        metadata=metadata
    )


# ── Quick test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_document = {
        'text': """
        The Business Development Program (BDP) provides interest-free repayable 
        contributions to small and medium-sized enterprises in Atlantic Canada. 
        Eligible businesses can receive up to 50% of project costs for activities 
        such as business expansion, modernizing equipment, marketing initiatives, 
        and skills development. To be eligible, businesses must be incorporated, 
        have been operating for at least one year, and demonstrate the ability to 
        repay the contribution. Applications are accepted on a continuous basis 
        and businesses are encouraged to contact their local ACOA office before 
        submitting. The program supports a wide range of sectors including 
        manufacturing, technology, tourism, and ocean industries.
        """,
        'program_name': 'ACOA Business Development Program',
        'province':     'ALL',
        'category':     'contribution',
        'funder':       'Atlantic Canada Opportunities Agency',
        'source_url':   'https://www.canada.ca/en/atlantic-canada-opportunities'
    }

    chunks = chunk_document(sample_document)

    print(f"✅ Generated {len(chunks)} chunks\n")
    for i, chunk in enumerate(chunks):
        print(f"--- Chunk {i} ({chunk['word_count']} words) ---")
        print(chunk['text'][:200])
        print(f"Program: {chunk['program_name']} | Province: {chunk['province']}")
        print()