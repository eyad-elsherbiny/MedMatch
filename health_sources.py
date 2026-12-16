"""Retrieve general health-topic references from the MedlinePlus Web Service."""
from html.parser import HTMLParser
import re
import threading
import time
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

SERVICE_URL = "https://wsearch.nlm.nih.gov/ws/query"
SOURCE_TTL_SECONDS = 12 * 60 * 60
MAX_RESULTS = 3
MAX_SUMMARY_LENGTH = 4000
MAX_CACHED_QUERIES = 256
_cache = {}
_cache_lock = threading.Lock()


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.skip_depth += 1
        elif tag in {"p", "li", "br", "div"} and not self.skip_depth:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in {"p", "li", "div"} and not self.skip_depth:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def _plain_text(markup):
    parser = _TextExtractor()
    parser.feed(markup)
    text = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", text)


def _parse_results(xml_content):
    root = ET.fromstring(xml_content)
    results = []
    for document in root.findall(".//document"):
        url = document.attrib.get("url", "")
        title = ""
        summary = ""
        topic = document.find(".//health-topic")
        if topic is not None:
            title = topic.attrib.get("title", "")
            url = topic.attrib.get("url", url)
            summary_element = topic.find("full-summary")
            if summary_element is not None:
                summary = _plain_text(summary_element.text or "")

        parsed_url = urlparse(url)
        if parsed_url.scheme != "https" or parsed_url.hostname != "medlineplus.gov":
            continue

        if not title or not summary:
            for content in document.findall("content"):
                if content.attrib.get("name") == "title" and not title:
                    title = _plain_text(content.text or "")
                elif content.attrib.get("name") == "FullSummary" and not summary:
                    summary = _plain_text(content.text or "")
        if title and summary:
            results.append({
                "title": title[:200],
                "url": url,
                "summary": summary[:MAX_SUMMARY_LENGTH],
            })
        if len(results) >= MAX_RESULTS:
            break
    return results


def search_health_topics(term):
    """Return up to three current MedlinePlus health topics for an English query."""
    term = re.sub(r"\s+", " ", term).strip()
    if not 2 <= len(term) <= 120:
        raise ValueError("Health-topic search term must contain 2 to 120 characters")

    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(term.casefold())
        if cached and now - cached[0] < SOURCE_TTL_SECONDS:
            return [item.copy() for item in cached[1]]

    query = urlencode({
        "db": "healthTopics",
        "term": term,
        "retmax": MAX_RESULTS,
        "rettype": "topic",
        "tool": "medmatch",
    })
    request = Request(
        f"{SERVICE_URL}?{query}",
        headers={"User-Agent": "MedMatch educational health-information app"},
    )
    with urlopen(request, timeout=8) as response:
        content = response.read(2_000_000)
    results = _parse_results(content)
    with _cache_lock:
        if len(_cache) >= MAX_CACHED_QUERIES:
            oldest_term = min(_cache, key=lambda cached_term: _cache[cached_term][0])
            del _cache[oldest_term]
        _cache[term.casefold()] = (time.monotonic(), results)
    return [item.copy() for item in results]
