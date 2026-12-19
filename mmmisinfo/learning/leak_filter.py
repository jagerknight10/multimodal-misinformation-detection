"""Anti-leakage temporal and fact-check domain filters for frozen search evidence."""

from __future__ import annotations

import copy
import re
import math
from datetime import datetime, timezone
from urllib.parse import urlparse

DEFAULT_BLOCKED_FACTCHECK_DOMAINS = (
    'snopes.com',
    'politifact.com',
    'factcheck.org',
    'fullfact.org',
    'leadstories.com',
    'checkyourfact.com',
    'africacheck.org',
    'boomlive.in',
    'altnews.in',
    'verafiles.org',
    'factcheck.afp.com',
)

DEFAULT_BLOCKED_URL_PATTERNS = (
    r'/fact[-_]?check',
    r'/factcheck/',
    r'ap-fact-check',
    r'reuters\.com/fact-check',
)


def parse_evidence_date(raw_date: str | int | float | None) -> float | None:
    """Parse common search/page date strings into UTC epoch seconds when absolute."""
    if raw_date is None or raw_date == '':
        return None
    if isinstance(raw_date, (int, float)):
        val = float(raw_date)
        if not math.isfinite(val):
            return None
        return val / 1000.0 if val > 1e11 else (val if val > 0 else None)
    text = str(raw_date).strip()
    if not text:
        return None
    if re.fullmatch(r'\d+(?:\.\d+)?', text):
        return parse_evidence_date(float(text))
    # Relative snippets like "2 days ago" cannot be safely anchored unless collection time is parsed;
    # treat unparseable relative strings conservatively as unknown rather than pre-publish.
    if re.search(r'\b(ago|yesterday|today|hours?|minutes?)\b', text, re.IGNORECASE):
        return None
    cleaned = re.sub(r'(\d+)(st|nd|rd|th)\b', r'\1', text).replace('Z', '+00:00')
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    except ValueError:
        pass
    formats = (
        '%b %d, %Y',
        '%B %d, %Y',
        '%d %b %Y',
        '%d %B %Y',
        '%Y-%m-%d',
        '%Y/%m/%d',
        '%m/%d/%Y',
    )
    for fmt in formats:
        try:
            dt = datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    # Fallback: extract YYYY-MM-DD prefix if present
    iso_match = re.search(r'\b(\d{4})-(\d{2})-(\d{2})\b', cleaned)
    if iso_match:
        try:
            dt = datetime(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
                tzinfo=timezone.utc,
            )
            return dt.timestamp()
        except ValueError:
            return None
    return None


def is_factcheck_url(
    url: str | None,
    blocked_domains: tuple[str, ...] = DEFAULT_BLOCKED_FACTCHECK_DOMAINS,
    blocked_patterns: tuple[str, ...] = DEFAULT_BLOCKED_URL_PATTERNS,
) -> bool:
    """Return True if URL belongs to a known fact-check domain or fact-check path."""
    if not url:
        return False
    parsed = urlparse(url.strip())
    host = (parsed.hostname or '').lower()
    if any(host == dom or host.endswith('.' + dom) for dom in blocked_domains):
        return True
    full = url.lower()
    return any(re.search(pattern, full) for pattern in blocked_patterns)


def filter_search_observation(
    observation: dict | None,
    publish_timestamp: float | None = None,
    block_factcheck_domains: bool = True,
    drop_undated_when_cutoff_set: bool = True,
) -> tuple[dict | None, dict]:
    """Filter a search observation in-memory to remove post-hoc or fact-check leakage."""
    if not observation or not isinstance(observation, dict):
        return observation, {'kept': 0, 'dropped_domain': 0, 'dropped_temporal': 0}
    filtered = copy.deepcopy(observation)
    kept = []
    dropped_domain = 0
    dropped_temporal = 0
    for source in filtered.get('sources', []):
        candidate_urls = (source.get('link', ''), source.get('final_url', ''))
        if block_factcheck_domains and any(is_factcheck_url(u) for u in candidate_urls):
            dropped_domain += 1
            continue
        if publish_timestamp is not None:
            src_ts = parse_evidence_date(source.get('page_date') or source.get('date'))
            if src_ts is None:
                if drop_undated_when_cutoff_set:
                    dropped_temporal += 1
                    continue
            elif src_ts > float(publish_timestamp):
                dropped_temporal += 1
                continue
        kept.append(source)
    filtered['sources'] = kept
    stats = {
        'kept': len(kept),
        'dropped_domain': dropped_domain,
        'dropped_temporal': dropped_temporal,
    }
    return filtered, stats


def filter_record_evidence(
    record: dict,
    block_factcheck_domains: bool = True,
    enforce_publish_cutoff: bool = True,
    drop_undated_when_cutoff_set: bool = True,
) -> tuple[dict, dict]:
    """Return a copy of record with leak-filtered frozen_search and inline evidence."""
    cleaned = copy.deepcopy(record)
    cutoff = parse_evidence_date(cleaned.get('publish_timestamp')) if enforce_publish_cutoff else None
    total_stats = {'kept': 0, 'dropped_domain': 0, 'dropped_temporal': 0}
    if 'frozen_search' in cleaned and isinstance(cleaned['frozen_search'], dict):
        obs, stats = filter_search_observation(
            cleaned['frozen_search'].get('observation'),
            publish_timestamp=cutoff,
            block_factcheck_domains=block_factcheck_domains,
            drop_undated_when_cutoff_set=drop_undated_when_cutoff_set,
        )
        cleaned['frozen_search']['observation'] = obs
        for key in total_stats:
            total_stats[key] += stats[key]
    if isinstance(cleaned.get('evidence'), list):
        kept_inline = []
        for item in cleaned['evidence']:
            url = item.get('url') or item.get('link') or ''
            if block_factcheck_domains and is_factcheck_url(url):
                total_stats['dropped_domain'] += 1
                continue
            if cutoff is not None:
                ev_ts = parse_evidence_date(item.get('date') or item.get('page_date'))
                if (ev_ts is None and drop_undated_when_cutoff_set) or (ev_ts is not None and ev_ts > cutoff):
                    total_stats['dropped_temporal'] += 1
                    continue
            kept_inline.append(item)
            total_stats['kept'] += 1
        cleaned['evidence'] = kept_inline
    # Do not expose raw cached search responses through traces to a later teacher.
    if isinstance(cleaned.get('frozen_search'), dict):
        cleaned['frozen_search']['trace'] = {'filtered': True, 'filter_version': 2}
    cleaned['evidence_policy'] = {
        'version': 2, 'blocked_factcheck_domains': block_factcheck_domains,
        'publication_cutoff': cutoff, 'drop_undated': drop_undated_when_cutoff_set,
        'mode': 'publication_date_filtered' if cutoff is not None else 'retrospective',
        'historical_page_contents_verified': False,
    }
    return cleaned, total_stats


def format_evidence_passages(record: dict, max_passages: int = 6, max_chars_per_passage: int = 500) -> str:
    """Extract compact, prompt-ready external evidence text from a (leak-filtered) record."""
    lines = []
    frozen = (record.get('frozen_search') or {}).get('observation') or {}
    for source in frozen.get('sources', []):
        title = (source.get('page_title') or source.get('title') or '').strip()
        date_str = str(source.get('page_date') or source.get('date') or '').strip()
        header = ' | '.join(part for part in (source.get('reference', ''), title, date_str) if part)
        passages = source.get('passages') or []
        if passages:
            for passage in passages:
                excerpt = str(passage.get('text') or '').strip()[:max_chars_per_passage]
                if excerpt:
                    lines.append(f"[{passage.get('reference', header)}] ({header}) {excerpt}")
                    if len(lines) >= max_passages:
                        return '\n'.join(lines)
        else:
            snippet = str(source.get('snippet') or '').strip()[:max_chars_per_passage]
            if snippet:
                lines.append(f"[{header or 'snippet'}] {snippet}")
                if len(lines) >= max_passages:
                    return '\n'.join(lines)
    for item in record.get('evidence') or []:
        text = str(item.get('text') or item.get('snippet') or '').strip()[:max_chars_per_passage]
        if text:
            ref = item.get('reference', 'evidence')
            lines.append(f'[{ref}] {text}')
            if len(lines) >= max_passages:
                break
    return '\n'.join(lines) if lines else 'No external evidence passages available.'
