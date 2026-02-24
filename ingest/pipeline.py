"""
pipeline.py — Master ingestion pipeline for GrantWise Atlantic
Runs scraping + PDF loading + chunking in one command.
Produces the processed chunks ready for embedding.
"""

import os
import json
from typing import List, Dict

from ingest.scraper import PROGRAM_SOURCES, build_document
from ingest.pdf_loader import PDF_SOURCES, load_pdf_document
from ingest.chunker import chunk_document


def run_ingestion(
    use_scraper: bool = True,
    use_pdfs: bool = True,
    skip_existing: bool = True
) -> List[Dict]:
    """
    Full ingestion pipeline:
      1. Scrape web pages
      2. Load PDFs
      3. Chunk all documents
      4. Save processed chunks to data/processed/

    Args:
        use_scraper:    Whether to run the web scraper
        use_pdfs:       Whether to load PDFs
        skip_existing:  Skip scraping if raw data already exists

    Returns:
        List of all processed chunks
    """
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/raw/pdfs', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)

    all_documents = []

    # ── Step 1: Web scraping ─────────────────────────────────────────────────
    scraped_path = 'data/raw/scraped_documents.json'

    if use_scraper:
        if skip_existing and os.path.exists(scraped_path):
            print("📂 Loading existing scraped documents (skip_existing=True)")
            with open(scraped_path) as f:
                scraped_docs = json.load(f)
        else:
            print(f"\n🌐 Scraping {len(PROGRAM_SOURCES)} web pages...")
            scraped_docs = []
            for source in PROGRAM_SOURCES:
                doc = build_document(**source)
                if doc:
                    scraped_docs.append(doc)

            with open(scraped_path, 'w') as f:
                json.dump(scraped_docs, f, indent=2)
            print(f"✅ Scraped {len(scraped_docs)} documents")

        all_documents.extend(scraped_docs)

    # ── Step 2: PDF loading ──────────────────────────────────────────────────
    if use_pdfs and PDF_SOURCES:
        print(f"\n📄 Loading {len(PDF_SOURCES)} PDFs...")
        pdf_docs = []
        for source in PDF_SOURCES:
            doc = load_pdf_document(**source)
            if doc:
                pdf_docs.append(doc)
        all_documents.extend(pdf_docs)
        print(f"✅ Loaded {len(pdf_docs)} PDFs")

    if not all_documents:
        print("❌ No documents loaded. Check your sources.")
        return []

    # ── Step 3: Chunking ─────────────────────────────────────────────────────
    print(f"\n✂️  Chunking {len(all_documents)} documents...")

    all_chunks = []
    for doc in all_documents:
        try:
            chunks = chunk_document(doc)
            all_chunks.extend(chunks)
            print(f"  ✅ {doc['program_name']} → {len(chunks)} chunks")
        except Exception as e:
            print(f"  ❌ Failed to chunk {doc.get('program_name', 'unknown')}: {e}")

    # ── Step 4: Save processed chunks ────────────────────────────────────────
    chunks_path = 'data/processed/chunks.json'
    with open(chunks_path, 'w') as f:
        json.dump(all_chunks, f, indent=2)

    # ── Step 5: Save program metadata summary ────────────────────────────────
    programs_seen = {}
    for chunk in all_chunks:
        name = chunk['program_name']
        if name not in programs_seen:
            programs_seen[name] = {
                'program_name': name,
                'province':     chunk['province'],
                'funder':       chunk['funder'],
                'category':     chunk['category'],
                'source_url':   chunk['source_url'],
                'chunk_count':  0
            }
        programs_seen[name]['chunk_count'] += 1

    metadata_path = 'data/processed/programs_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(list(programs_seen.values()), f, indent=2)

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"🎉 Ingestion complete!")
    print(f"   Documents processed : {len(all_documents)}")
    print(f"   Total chunks created: {len(all_chunks)}")
    print(f"   Unique programs     : {len(programs_seen)}")
    print(f"   Chunks saved to     : {chunks_path}")
    print(f"   Metadata saved to   : {metadata_path}")

    # Province breakdown
    province_counts = {}
    for chunk in all_chunks:
        p = chunk['province']
        province_counts[p] = province_counts.get(p, 0) + 1

    print(f"\n   Chunks by province:")
    for province, count in sorted(province_counts.items()):
        label = {
            'ALL': 'Federal (all provinces)',
            'NB':  'New Brunswick',
            'NS':  'Nova Scotia',
            'PEI': 'Prince Edward Island',
            'NL':  'Newfoundland & Labrador'
        }.get(province, province)
        print(f"     {label:<30} {count}")

    return all_chunks


if __name__ == "__main__":
    chunks = run_ingestion(
        use_scraper=True,
        use_pdfs=True,
        skip_existing=False   # Set to True after first run to save time
    )