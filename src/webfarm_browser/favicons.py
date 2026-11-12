"""Site favicons for the UI: fetched once per host from the site itself, cached on disk.

The page's ``<link rel="icon">`` is tried first (many sites, e.g. epa.gov, do not serve
``/favicon.ico``), then ``/favicon.ico``. The server fetches on the UI's behalf, so only real
public hostnames are accepted: no IP literals, and every address the name or a redirect resolves
to must be globally routable (no localhost or lab-network targets).
"""
import asyncio
from html.parser import HTMLParser
import ipaddress
from pathlib import Path
import re
import socket
import time
from urllib.parse import urljoin, urlparse

HOSTNAME = re.compile(r'^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}$')
MAX_BYTES = 256 * 1024
MISS_TTL = 24 * 3600          # retry hosts without an icon after a day
USER_AGENT = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) '
              'Chrome/124.0.0.0 Safari/537.36')
TYPES = {'.ico': 'image/x-icon', '.png': 'image/png', '.svg': 'image/svg+xml', '.gif': 'image/gif',
         '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp'}


def normalise_host(host):
    """Lower-case hostname, or ValueError if it is not a plain DNS name."""
    host = (host or '').strip().lower().rstrip('.')
    if not HOSTNAME.match(host):
        raise ValueError('Not a hostname')
    return host


def is_public(host):
    """True if every address the hostname resolves to is globally routable."""
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    addresses = {info[4][0] for info in infos}
    return bool(addresses) and all(ipaddress.ip_address(a.split('%')[0]).is_global for a in addresses)


class _IconLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag != 'link':
            return
        a = {k.lower(): (v or '') for k, v in attrs}
        rel = a.get('rel', '').lower().split()
        if 'icon' in rel or 'apple-touch-icon' in rel:
            self.links.append({'rel': rel, 'href': a.get('href', ''), 'sizes': a.get('sizes', ''), 'type': a.get('type', '')})


def icon_candidates(html, base_url):
    """Icon URLs from a page, best first: rel=icon (svg, then larger png), apple-touch-icon."""
    parser = _IconLinks()
    try:
        parser.feed(html)
    except Exception:
        return []

    def rank(link):
        size = max((int(n) for n in re.findall(r'(\d+)x\d+', link['sizes'])), default=0)
        touch = 'apple-touch-icon' in link['rel']
        return (touch, 0 if link['type'] == 'image/svg+xml' or link['href'].endswith('.svg') else 1, -min(size, 64))

    out = []
    for link in sorted(parser.links, key=rank):
        href = link['href'].strip()
        if href and not href.startswith('data:'):
            out.append(urljoin(base_url, href))
    return out


async def fetch_favicon(host, client=None):
    """(bytes, content type) for a public host's favicon, or None."""
    import httpx
    if not await asyncio.to_thread(is_public, host):
        return None
    own = client is None
    client = client or httpx.AsyncClient(timeout=6.0, follow_redirects=True, headers={'User-Agent': USER_AGENT})
    try:
        candidates = []
        try:
            page = await client.get(f'https://{host}/')
            if page.status_code == 200 and 'html' in page.headers.get('content-type', ''):
                candidates = icon_candidates(page.text[:300_000], str(page.url))
        except httpx.HTTPError:
            pass
        candidates.append(f'https://{host}/favicon.ico')
        for url in candidates:
            parsed = urlparse(url)
            if parsed.scheme not in ('http', 'https') or not parsed.hostname:
                continue
            if parsed.hostname != host and not await asyncio.to_thread(is_public, parsed.hostname):
                continue
            try:
                response = await client.get(url)
            except httpx.HTTPError:
                continue
            final = urlparse(str(response.url)).hostname
            if final and final != parsed.hostname and not await asyncio.to_thread(is_public, final):
                continue
            body = response.content
            kind = response.headers.get('content-type', '').split(';')[0].strip().lower()
            if not kind.startswith('image/'):
                kind = TYPES.get(Path(parsed.path).suffix.lower(), '')
            if response.status_code == 200 and kind.startswith('image/') and 0 < len(body) <= MAX_BYTES:
                return body, kind
        return None
    finally:
        if own:
            await client.aclose()


class FaviconCache:
    """``<dir>/<host>.icon`` + ``.type``; ``.miss`` remembers hosts without an icon."""

    def __init__(self, directory, fetch=fetch_favicon, clock=time.time):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fetch, self.clock = fetch, clock
        self._locks = {}

    async def get(self, host):
        host = normalise_host(host)
        icon, kind, miss = self.dir/f'{host}.icon', self.dir/f'{host}.type', self.dir/f'{host}.miss'
        lock = self._locks.setdefault(host, asyncio.Lock())
        async with lock:
            if icon.exists() and kind.exists():
                return icon.read_bytes(), kind.read_text()
            if miss.exists() and self.clock() - miss.stat().st_mtime < MISS_TTL:
                return None
            found = await self.fetch(host)
            if found is None:
                miss.touch()
                return None
            body, content_type = found
            icon.write_bytes(body)
            kind.write_text(content_type)
            miss.unlink(missing_ok=True)
            return body, content_type
