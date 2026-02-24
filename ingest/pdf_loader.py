"""
pdf_loader.py — PDF text extraction for GrantWise Atlantic
Extracts text from downloaded government program PDFs.
"""

import os
import json
from typing import Dict, List, Optional

import fitz  # PyMuPDF


def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """
    Extract all text from a PDF file.

    Args:
        pdf_path: Path to the PDF file

    Returns:
        Extracted text string, or None if extraction failed
    """
    try:
        doc = fitz.open(pdf_path)
        pages_text = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")
            if text.strip():
                pages_text.append(text)

        doc.close()
        full_text = '\n\n'.join(pages_text)
        return full_text if len(full_text.strip()) > 100 else None

    except Exception as e:
        print(f"  ⚠️  Failed to extract {pdf_path}: {e}")
        return None


def load_pdf_document(
    pdf_path: str,
    program_name: str,
    province: str,
    funder: str,
    category: str = 'unknown',
    source_url: str = ''
) -> Optional[Dict]:
    """
    Load a PDF and return a document dict ready for chunking.

    Args:
        pdf_path:     Local path to the PDF
        program_name: Human-readable program name
        province:     "NB", "NS", "PEI", "NL", or "ALL"
        funder:       Funding organization name
        category:     "grant", "loan", "contribution", "advisory"
        source_url:   Original URL the PDF was downloaded from

    Returns:
        Document dict or None if extraction failed
    """
    if not os.path.exists(pdf_path):
        print(f"  ❌ File not found: {pdf_path}")
        return None

    print(f"  📄 Loading PDF: {program_name} ...")
    text = extract_text_from_pdf(pdf_path)

    if text is None:
        print(f"  ❌ Could not extract text from {pdf_path}")
        return None

    print(f"  ✅ Extracted {len(text.split())} words from {os.path.basename(pdf_path)}")

    return {
        'text':         text,
        'program_name': program_name,
        'province':     province,
        'funder':       funder,
        'category':     category,
        'source_url':   source_url or pdf_path,
    }


# ── PDF sources — add downloaded PDFs here ───────────────────────────────────
# Download PDFs manually from government sites and place in data/raw/pdfs/
# Then register them here.

PDF_SOURCES = [
    # Example — uncomment and fill in as you download PDFs:
    # {
    #     'pdf_path':     'data/raw/pdfs/acoa_bdp_guide.pdf',
    #     'program_name': 'ACOA Business Development Program Guide',
    #     'province':     'ALL',
    #     'funder':       'Atlantic Canada Opportunities Agency (ACOA)',
    #     'category':     'contribution',
    #     'source_url':   'https://www.canada.ca/en/atlantic-canada-opportunities',
    # },
]


# ── Run PDF loader ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs('data/raw/pdfs', exist_ok=True)
    os.makedirs('data/raw', exist_ok=True)

    if not PDF_SOURCES:
        print("ℹ️  No PDF sources configured yet.")
        print("   Download PDFs from government sites → place in data/raw/pdfs/")
        print("   Then register them in PDF_SOURCES in this file.")
    else:
        documents = []
        failed = []

        print(f"\n📚 Loading {len(PDF_SOURCES)} PDFs...\n")

        for source in PDF_SOURCES:
            doc = load_pdf_document(**source)
            if doc:
                documents.append(doc)
            else:
                failed.append(source['program_name'])

        # Save extracted documents
        output_path = 'data/raw/pdf_documents.json'
        with open(output_path, 'w') as f:
            json.dump(documents, f, indent=2)

        print(f"\n{'='*50}")
        print(f"✅ Successfully loaded: {len(documents)} PDFs")
        print(f"❌ Failed: {len(failed)}")
        print(f"📁 Saved to: {output_path}")