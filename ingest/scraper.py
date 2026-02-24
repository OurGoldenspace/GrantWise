"""
scraper.py — Web page scraper for GrantWise Atlantic
Fetches and cleans government funding program pages.
"""

import time
import requests
from bs4 import BeautifulSoup
from typing import Dict, Optional


# ── Headers to avoid being blocked ──────────────────────────────────────────
HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/120.0.0.0 Safari/537.36'
    )
}


def scrape_page(url: str, delay: float = 1.5) -> Optional[str]:
    """
    Fetch a web page and return clean body text.
    Removes nav, header, footer, and script noise.

    Args:
        url:   URL to fetch
        delay: Seconds to wait before request (be polite to servers)

    Returns:
        Clean text string, or None if fetch failed
    """
    time.sleep(delay)

    try:
        response = requests.get(url, headers=HEADERS, timeout=15)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"  ⚠️  Failed to fetch {url}: {e}")
        return None

    soup = BeautifulSoup(response.text, 'html.parser')

    # Remove noise elements
    for tag in soup(['script', 'style', 'nav', 'header', 'footer',
                     'aside', 'form', 'noscript', 'iframe']):
        tag.decompose()

    # Try to find main content area first (better signal)
    main = (
        soup.find('main') or
        soup.find('div', {'id': 'content'}) or
        soup.find('div', {'class': 'content'}) or
        soup.find('article') or
        soup.find('div', {'role': 'main'}) or
        soup.body
    )

    if main is None:
        return None

    # Extract text with spacing between block elements
    text = main.get_text(separator=' ', strip=True)

    # Basic cleanup
    import re
    text = re.sub(r'\s{2,}', ' ', text)
    text = text.strip()

    return text if len(text) > 200 else None


def build_document(
    url: str,
    program_name: str,
    province: str,
    funder: str,
    category: str = 'unknown',
    delay: float = 1.5
) -> Optional[Dict]:
    """
    Scrape a URL and return a document dict ready for chunking.

    Args:
        url:          Page URL
        program_name: Human-readable program name
        province:     "NB", "NS", "PEI", "NL", or "ALL"
        funder:       Funding organization name
        category:     "grant", "loan", "contribution", "advisory"
        delay:        Polite delay in seconds

    Returns:
        Document dict or None if scrape failed
    """
    print(f"  🌐 Scraping: {program_name} ...")
    text = scrape_page(url, delay=delay)

    if text is None:
        print(f"  ❌ No content retrieved for {program_name}")
        return None

    print(f"  ✅ Retrieved {len(text.split())} words")

    return {
        'text':         text,
        'program_name': program_name,
        'province':     province,
        'funder':       funder,
        'category':     category,
        'source_url':   url,
    }


# ── VERIFIED Program URLs — Atlantic Canada ──────────────────────────────────
# All URLs verified February 2026
# province: "ALL" = federal (applies to all 4 provinces)

PROGRAM_SOURCES = [

    # ════════════════════════════════════════════════════════════════════════
    # FEDERAL / PAN-ATLANTIC
    # ════════════════════════════════════════════════════════════════════════

    {
        'url': 'https://www.canada.ca/en/atlantic-canada-opportunities/services/business-development-program.html',
        'program_name': 'ACOA Business Development Program (BDP)',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'contribution',
    },
    {
        'url': 'https://www.canada.ca/en/atlantic-canada-opportunities/services/programs.html',
        'program_name': 'ACOA Programs and Initiatives Overview',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'contribution',
    },
    {
        'url': 'https://www.canada.ca/en/atlantic-canada-opportunities/services/regional-defence-investment-initiative.html',
        'program_name': 'ACOA Regional Defence Investment Initiative (RDII)',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'contribution',
    },
    {
        'url': 'https://www.canada.ca/en/atlantic-canada-opportunities/corporate/transparency/2024-25-departmental-plan/transfer-payment-programs.html',
        'program_name': 'ACOA Transfer Payment Programs — BDP and REGI Details',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'contribution',
    },
    {
        'url': 'https://nrc.canada.ca/en/support-technology-innovation/nrc-irap-support-smes',
        'program_name': 'NRC Industrial Research Assistance Program (IRAP)',
        'province': 'ALL',
        'funder': 'National Research Council Canada (NRC)',
        'category': 'grant',
    },
    {
        'url': 'https://www.bdc.ca/en/financing/business-loans/small-business-loan',
        'program_name': 'BDC Small Business Loan',
        'province': 'ALL',
        'funder': 'Business Development Bank of Canada (BDC)',
        'category': 'loan',
    },
    {
        'url': 'https://www.bdc.ca/en/financing',
        'program_name': 'BDC Financing Programs Overview',
        'province': 'ALL',
        'funder': 'Business Development Bank of Canada (BDC)',
        'category': 'loan',
    },
    {
        'url': 'https://hellodarwin.com/business-aid/organizations/atlantic-canada-opportunities-agency',
        'program_name': 'ACOA Funding Programs Comprehensive Overview',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'contribution',
    },
    {
        'url': 'https://atlanticcanadabusinessgrants.com/atlantic-canada/acoa-grants/',
        'program_name': 'ACOA Grants — Atlantic Canada Business Grants Guide',
        'province': 'ALL',
        'funder': 'Atlantic Canada Opportunities Agency (ACOA)',
        'category': 'grant',
    },
    {
        'url': 'https://funding.ryan.com/government-funding-regions/atlantic/',
        'program_name': 'Atlantic Canada Government Funding Directory',
        'province': 'ALL',
        'funder': 'Various Atlantic Canada Funders',
        'category': 'grant',
    },
    {
        'url': 'https://hellodarwin.com/business-aid/grants-and-funding/small-businesses/atlantic',
        'program_name': 'Atlantic Canada Small Business Grants Overview 2026',
        'province': 'ALL',
        'funder': 'Various Atlantic Canada Funders',
        'category': 'grant',
    },

    # ════════════════════════════════════════════════════════════════════════
    # NEW BRUNSWICK
    # ════════════════════════════════════════════════════════════════════════

    {
        'url': 'https://www.opportunitiesnb.ca/programs/',
        'program_name': 'Opportunities NB — Programs Overview',
        'province': 'NB',
        'funder': 'Opportunities New Brunswick (ONB)',
        'category': 'contribution',
    },
    {
        'url': 'https://www.cbdc.ca/en/financing',
        'program_name': 'CBDC Business Financing — Atlantic Canada',
        'province': 'ALL',
        'funder': 'Community Business Development Corporation (CBDC)',
        'category': 'loan',
    },
    {
        'url': 'https://atlanticcanadabusinessgrants.com/new-brunswick-business-grants/',
        'program_name': 'New Brunswick Business Grants Overview 2025',
        'province': 'NB',
        'funder': 'Various NB Funders',
        'category': 'grant',
    },

    # ════════════════════════════════════════════════════════════════════════
    # NOVA SCOTIA
    # ════════════════════════════════════════════════════════════════════════

    {
        'url': 'https://investnovascotia.ca/',
        'program_name': 'Invest Nova Scotia — Programs Overview',
        'province': 'NS',
        'funder': 'Nova Scotia Business Inc. (NSBI) / Invest Nova Scotia',
        'category': 'contribution',
    },
    {
        'url': 'https://investnovascotia.ca/funding/faq',
        'program_name': 'Invest Nova Scotia Funding FAQ',
        'province': 'NS',
        'funder': 'Nova Scotia Business Inc. (NSBI) / Invest Nova Scotia',
        'category': 'contribution',
    },
    {
        'url': 'https://atlanticcanadabusinessgrants.com/nova-scotia-business-grants/',
        'program_name': 'Nova Scotia Business Grants Overview 2025',
        'province': 'NS',
        'funder': 'Various NS Funders',
        'category': 'grant',
    },
    {
        'url': 'https://quickbooks.intuit.com/ca/resources/funding-financing/small-business-grants-nova-scotia/',
        'program_name': 'Nova Scotia Small Business Grants — NSBI EDP and START Programs',
        'province': 'NS',
        'funder': 'Nova Scotia Business Inc. (NSBI)',
        'category': 'grant',
    },

    # ════════════════════════════════════════════════════════════════════════
    # PRINCE EDWARD ISLAND
    # ════════════════════════════════════════════════════════════════════════

    {
        'url': 'https://www.princeedwardisland.ca/en/topic/business-financing',
        'program_name': 'PEI Business Financing Programs',
        'province': 'PEI',
        'funder': 'Government of Prince Edward Island',
        'category': 'loan',
    },

    # ════════════════════════════════════════════════════════════════════════
    # NEWFOUNDLAND & LABRADOR
    # ════════════════════════════════════════════════════════════════════════

    {
        'url': 'https://www.gov.nl.ca/ibrd/business-development/',
        'program_name': 'Newfoundland and Labrador Business Development Programs',
        'province': 'NL',
        'funder': 'Government of Newfoundland and Labrador',
        'category': 'contribution',
    },
    {
        'url': 'https://genesiscentre.ca/programs/',
        'program_name': 'Genesis Centre Startup Programs — Newfoundland',
        'province': 'NL',
        'funder': 'Genesis Centre',
        'category': 'advisory',
    },
]


# ── Run scraper ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    import os

    os.makedirs('data/raw', exist_ok=True)

    documents = []
    failed = []

    print(f"\n🚀 Starting scrape of {len(PROGRAM_SOURCES)} programs...\n")

    for source in PROGRAM_SOURCES:
        doc = build_document(**source)
        if doc:
            documents.append(doc)
        else:
            failed.append(source['program_name'])

    # Save raw documents
    output_path = 'data/raw/scraped_documents.json'
    with open(output_path, 'w') as f:
        json.dump(documents, f, indent=2)

    print(f"\n{'='*50}")
    print(f"✅ Successfully scraped: {len(documents)} programs")
    print(f"❌ Failed: {len(failed)}")
    if failed:
        for name in failed:
            print(f"   - {name}")
    print(f"📁 Saved to: {output_path}")