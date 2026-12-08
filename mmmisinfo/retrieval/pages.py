"""Read public result pages and select quoted passages without model calls."""

import hashlib
import ipaddress
import json
import re
import socket
import ssl
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.parse import urldefrag, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

import certifi

MAX_PAGES = 3
MAX_PAGE_ATTEMPTS = 5
MAX_BYTES = 12_000_000
TIMEOUT_SECONDS = 15
MAX_PASSAGES = 3
PASSAGE_CHARS = 1200
STOP_WORDS = frozenset('a an and are as at be been by for from had has have in is it '
                       'its of on or that the their this to was were which who with'.split())


def reader_settings():
    return {'method': 'article-passages-v1', 'extractor': 'trafilatura',
            'extractor_version': version('trafilatura'), 'max_pages_per_search': MAX_PAGES,
            'max_page_attempts_per_search': MAX_PAGE_ATTEMPTS,
            'max_bytes': MAX_BYTES, 'timeout_seconds': TIMEOUT_SECONDS,
            'max_passages_per_page': MAX_PASSAGES, 'passage_chars': PASSAGE_CHARS}


def _check_public_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('Page URL must be public HTTP or HTTPS without credentials')
    addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == 'https' else 80),
                                   type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError('Page URL resolves to a non-public address')


class _PublicRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _save(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def cached_page(url, cache_dir):
    """Return (page, cache path, cache hit). Failed reads are saved but retried."""
    from trafilatura import extract

    url = urldefrag(url)[0]
    settings = reader_settings()
    key = hashlib.sha256(json.dumps({'url': url, **settings}, sort_keys=True).encode()).hexdigest()[:24]
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{key}.json'
    if path.is_file():
        saved = json.loads(path.read_text())
        if saved.get('read_status') == 'read':
            return saved, path, True
    page = {'url': url, 'reader': settings, 'read_status': 'failed',
            'retrieved_at_utc': datetime.now(timezone.utc).isoformat()}
    stage = 'fetch'
    try:
        _check_public_url(url)
        opener = build_opener(_PublicRedirects(), HTTPSHandler(
            context=ssl.create_default_context(cafile=certifi.where())))
        request = Request(url, headers={'User-Agent': 'Mozilla/5.0 (compatible; MMMisinfo/0.1)',
                                       'Accept': 'text/html,application/xhtml+xml,text/plain',
                                       'Accept-Encoding': 'identity'})
        with opener.open(request, timeout=TIMEOUT_SECONDS) as response:
            page.update(final_url=response.geturl(), http_status=response.status,
                        content_type=response.headers.get_content_type())
            body = response.read(MAX_BYTES + 1)
        page.update(downloaded_bytes=len(body), body_complete=len(body) <= MAX_BYTES)
        raw_path = root / (hashlib.sha256(body).hexdigest() + '.body')
        _save(raw_path, body)
        page['body_path'] = str(raw_path.resolve())
        if len(body) > MAX_BYTES:
            raise ValueError(f'Page exceeds {MAX_BYTES} bytes; saved body is incomplete')
        if page['content_type'] not in ('text/html', 'application/xhtml+xml', 'text/plain'):
            raise ValueError(f"Unsupported page type: {page['content_type']}")
        stage = 'extract'
        if page['content_type'] == 'text/plain':
            article = {'text': body.decode('utf-8', errors='replace')}
        else:
            extracted = extract(body, url=page['final_url'], output_format='json',
                                with_metadata=True, include_comments=False, include_tables=False,
                                favor_precision=True)
            article = json.loads(extracted) if extracted else {}
        text = article.get('text', '').strip()
        if not text:
            raise ValueError('No article text could be extracted; page may require browser access')
        page.update(read_status='read', text=text,
                    **{name: article.get(name) for name in ('title', 'date', 'author', 'hostname')})
    except Exception as exc:
        page.update(error=f'{type(exc).__name__}: {exc}'[:700], error_stage=stage)
        if isinstance(exc, HTTPError):
            page['http_status'] = exc.code
            exc.close()
    _save(path, json.dumps(page, ensure_ascii=False, indent=2).encode())
    return page, path, False


def select_passages(text, query):
    """Rank verbatim text chunks by query terms, then retain document order."""
    terms = set(re.findall(r'[^\W_]+', query.casefold())) - STOP_WORDS
    chunks, start = [], 0
    while start < len(text):
        end = min(start + PASSAGE_CHARS, len(text))
        if end < len(text):
            boundary = text.rfind('\n', start + PASSAGE_CHARS // 2, end)
            if boundary < 0:
                boundary = text.rfind(' ', start + PASSAGE_CHARS // 2, end)
            if boundary >= 0:
                end = boundary
        left = start
        while left < end and text[left].isspace():
            left += 1
        right = end
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            words = set(re.findall(r'[^\W_]+', text[left:right].casefold()))
            chunks.append({'start_char': left, 'end_char': right, 'text': text[left:right],
                           'query_term_matches': len(terms & words)})
        start = end
    matched = [chunk for chunk in chunks if chunk['query_term_matches']]
    # No matching terms is not a contradiction. Retain opening context and say so.
    candidates = matched or chunks
    selected = sorted(candidates, key=lambda c: (-c['query_term_matches'], c['start_char']))[:MAX_PASSAGES]
    return sorted(selected, key=lambda c: c['start_char'])
