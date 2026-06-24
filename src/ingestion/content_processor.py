import re
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Boilerplate detection ---------------------------------------------
# Audit of the live vault (data/rbi_vault) showed 71% of stored chunks were
# pure site furniture: the global nav bar, a month/year archive picker that
# is repeated on every single RBI press-release page, and the footer/social
# links block. None of that is regulatory content, but soup.get_text() on
# the raw page pulled all of it in, and it was being chunked and embedded
# right alongside the actual press release text. That's wasted storage and,
# more importantly, noise competing for space in every top-k retrieval.
#
# RBI's press release pages don't expose a clean, stable CSS selector for
# the content body (it's a generic CMS template), so rather than scrape a
# brittle DOM selector, we anchor on two text markers that are consistent
# across releases: the page always states "Press Releases ( N kb ) Date :
# <date>" immediately before the real content, and the archive picker
# always begins with the literal month sequence "January February March
# ... December". We slice between those markers and fall back to the
# original behaviour if either marker is missing, so a future template
# change degrades gracefully instead of silently returning nothing.

_START_MARKER = re.compile(r"Press Releases\s*\(\s*\d+\s*kb\s*\)\s*Date\s*:\s*[A-Za-z]+\s+\d{1,2},\s*\d{4}")
_CALENDAR_MARKER = re.compile(r"January\s+February\s+March\s+April\s+May\s+June\s+July\s+August\s+September\s+October\s+November\s+December", re.I)
_FOOTER_MARKERS = [
    re.compile(r"YouTube Instagram Facebook", re.I),
    re.compile(r"Sitemap\s*\|\s*Disclaimer", re.I),
]


def clean_content(raw_text):
    """Strips RBI site furniture (nav bar, archive calendar widget, footer)
    out of a raw scraped page, isolating the actual press-release body.

    Falls back to the original raw text if the expected markers aren't
    found, so a page-template change doesn't silently drop everything.
    """
    if not raw_text:
        return raw_text

    start_matches = list(_START_MARKER.finditer(raw_text))
    start_idx = start_matches[-1].end() if start_matches else 0

    end_idx = len(raw_text)
    cal_match = _CALENDAR_MARKER.search(raw_text, pos=start_idx)
    if cal_match:
        end_idx = min(end_idx, cal_match.start())
    for footer_pattern in _FOOTER_MARKERS:
        footer_match = footer_pattern.search(raw_text, pos=start_idx)
        if footer_match:
            end_idx = min(end_idx, footer_match.start())

    cleaned = raw_text[start_idx:end_idx].strip()

    # Sanity guard: if our slicing left almost nothing (e.g. markers were
    # found in an unexpected order on some edge-case page), don't return a
    # near-empty string -- fall back to the raw text so the pipeline still
    # has *something* to chunk rather than failing silently.
    if len(cleaned) < 50:
        return raw_text.strip()

    return cleaned


def is_boilerplate_chunk(chunk_text):
    """Defense-in-depth filter applied at chunk level (after chunking),
    in case clean_content() didn't fully isolate the body on a given page.
    """
    if _CALENDAR_MARKER.search(chunk_text):
        return True
    if re.search(r"Skip to main content", chunk_text, re.I):
        return True
    for footer_pattern in _FOOTER_MARKERS:
        if footer_pattern.search(chunk_text):
            return True
    return False


def scrape_content(url):
    """Visits the RBI link and pulls the actual text of the regulation,
    with site navigation/calendar/footer boilerplate stripped out."""
    try:
        response = requests.get(url, timeout=10)
        soup = BeautifulSoup(response.text, 'html.parser')

        # RBI content is usually inside a table or specific div
        # We'll grab all text for now and clean it
        text = soup.get_text(separator=' ', strip=True)
        return clean_content(text)
    except Exception as e:
        print(f"Failed to scrape {url}: {e}")
        return ""

def chunk_text(text):
    """Breaks long regulations into bite-sized pieces for the AI.

    clean_content() already strips the nav/calendar/footer boilerplate
    out of the raw page before this runs, but we filter at the chunk
    level too as a defense-in-depth check, in case a future RBI page
    template doesn't match the marker patterns clean_content() expects.
    """
    # A 'System Thinking' move: LLMs have a limit on how much they can read at once.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = splitter.split_text(text)
    return [c for c in chunks if not is_boilerplate_chunk(c)]