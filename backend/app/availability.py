"""Submission-status checker. Conservative: anything unclear is 'Unverified'.
Reads only the venue's own page, respects robots.txt, blocks private network addresses."""
import ipaddress, re, socket
import http.client
import ssl
from datetime import datetime, timezone, date
from urllib.parse import urlparse, urljoin
from urllib.robotparser import RobotFileParser
from dateutil import parser as dparse

UA = "ResearchPilotBot/1.0 (+status check for researchers)"
MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_RE = re.compile(
    rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\.?,?\s+\d{{4}}|{MONTH}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}})\b", re.I)
DEADLINE_KW = re.compile(r"deadline|due date|submission (?:due|closes|ends)|submit(?:ted)? (?:by|before)|paper submission|manuscript submission|abstract submission|closes? on", re.I)
OPEN_KW = re.compile(r"call for papers|cfp|submit (?:your|a) (?:paper|manuscript)|submissions? (?:are )?(?:now )?open|now accepting|accepting submissions", re.I)
OPENS_LATER = re.compile(r"submissions? (?:will )?open(?:s)? (?:on|in|from)|opens? on|portal opens", re.I)
CLOSED_KW = re.compile(r"submissions? (?:are |is |have )?(?:now )?closed|call for papers (?:is |has )?closed|no longer accepting|not (?:currently )?accepting (?:new )?submissions", re.I)
CONT_KW = re.compile(r"rolling (?:basis|submission|admission)|continuous(?:ly)? (?:submission|accept|publication)|accepts? submissions? (?:on a )?(?:rolling|continuous|year[- ]round)|submissions? (?:are )?(?:accepted|welcome) (?:on a )?(?:rolling|continuous|year[- ]round|throughout the year)|no (?:submission )?deadline", re.I)


def _safe_host(host):
    try:
        try:
            literal = ipaddress.ip_address(host)
            addresses = [literal]
        except ValueError:
            addresses = [ipaddress.ip_address(sa[0]) for fam, _, _, _, sa in socket.getaddrinfo(host, None)]
        if not addresses:
            return False
        for ip in addresses:
            if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                    or ip.is_multicast or ip.is_unspecified):
                return False
        return True
    except Exception:
        return False


def _fetch(url, hops=3):
    for _ in range(hops + 1):
        p = urlparse(url)
        if p.scheme not in ("http", "https") or not p.hostname or not _safe_host(p.hostname):
            raise ValueError("URL is not a public http(s) address.")
        port = p.port or (443 if p.scheme == "https" else 80)
        literal_addresses = []
        try:
            literal = ipaddress.ip_address(p.hostname)
            literal_addresses = [literal]
        except ValueError:
            resolved = socket.getaddrinfo(p.hostname, port, type=socket.SOCK_STREAM)
            literal_addresses = [ipaddress.ip_address(item[4][0]) for item in resolved]
        public_addresses = []
        for address in literal_addresses:
            if not (address.is_private or address.is_loopback or address.is_link_local
                    or address.is_reserved or address.is_multicast or address.is_unspecified):
                public_addresses.append(str(address))
        if not public_addresses:
            raise ValueError("URL is not a public http(s) address.")

        # Pin the validated IP and never ask the system resolver again.
        sock = None
        last_error = None
        for address in public_addresses:
            try:
                sock = socket.create_connection((address, port), timeout=10)
                if p.scheme == "https":
                    context = ssl.create_default_context()
                    sock = context.wrap_socket(sock, server_hostname=p.hostname)
                break
            except Exception as e:
                last_error = e
        if sock is None:
            raise ValueError(f"Could not connect to a validated public address: {last_error}")

        conn = http.client.HTTPConnection(p.hostname, port, timeout=10)
        conn.sock = sock
        path = p.path or "/"
        if p.query:
            path += "?" + p.query
        hostname = f"[{p.hostname}]" if ":" in p.hostname else p.hostname
        default_port = 443 if p.scheme == "https" else 80
        host_header = f"{hostname}:{port}" if port != default_port else hostname
        conn.request("GET", path, headers={
            "Host": host_header,
            "User-Agent": UA,
            "Accept-Encoding": "identity",
        })
        r = conn.getresponse()
        status = r.status
        location = r.getheader("location")
        if status in (301, 302, 303, 307, 308) and location:
            r.close()
            conn.close()
            url = urljoin(url, location)
            continue
        if status >= 400:
            r.close()
            conn.close()
            raise ValueError(f"Venue returned HTTP {status}.")
        content_length = r.getheader("content-length")
        if content_length and int(content_length) > 1_500_000:
            r.close()
            conn.close()
            raise ValueError("Response is larger than 1.5 MB.")
        chunks = []
        total = 0
        while True:
            chunk = r.read(64 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > 1_500_000:
                r.close()
                conn.close()
                raise ValueError("Response is larger than 1.5 MB.")
            chunks.append(chunk)
        r.close()
        conn.close()
        return url, b"".join(chunks).decode(r.headers.get_content_charset() or "utf-8", errors="replace")
    raise ValueError("Too many redirects.")


def _robots_ok(url):
    p = urlparse(url)
    try:
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        _, body = _fetch(robots_url)
        rp = RobotFileParser()
        rp.parse(body.splitlines())
        return rp.can_fetch(UA, url)
    except Exception:
        return True


def _text(html):
    html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", re.sub(r"&nbsp;|&#160;", " ", html))


def classify(text, today=None):
    """Pure function (unit-tested). Returns status, observed_deadline, evidence, note."""
    today = today or date.today()
    def snippet(m, pad=110):
        return text[max(0, m.start() - pad): m.end() + pad].strip()
    m = CLOSED_KW.search(text)
    if m:
        return "Closed", "", snippet(m), "Page states submissions are closed."
    deadlines = []
    for km in DEADLINE_KW.finditer(text):
        window = text[km.start(): km.end() + 90]
        for dm in DATE_RE.finditer(window):
            try:
                d = dparse.parse(dm.group(1), fuzzy=False).date()
                deadlines.append((d, snippet(km, 80)))
            except Exception:
                pass
    future = sorted([x for x in deadlines if x[0] >= today])
    past = sorted([x for x in deadlines if x[0] < today])
    m = OPENS_LATER.search(text)
    if m:
        for dm in DATE_RE.finditer(text[m.start(): m.end() + 60]):
            try:
                d = dparse.parse(dm.group(1)).date()
                if d > today:
                    return "Upcoming", d.isoformat(), snippet(m), "Page states a future opening date."
            except Exception:
                pass
    m = CONT_KW.search(text)
    if m and not future:
        return "Continuous submission", "", snippet(m), "Page states rolling/continuous submissions."
    if future:
        d, ev = future[0]
        if OPEN_KW.search(text):
            return "Open", d.isoformat(), ev, "A future deadline appears alongside a call for submissions."
        return "Upcoming", d.isoformat(), ev, "A future deadline appears, but the page does not clearly say submissions are open."
    if past and not m:
        d, ev = past[-1]
        return "Closed", d.isoformat(), ev, "The most recent deadline on the page has passed."
    return "Unverified", "", "", "No clear submission-status statement found on this page."


def check_url(url):
    checked_at = datetime.now(timezone.utc)
    base = {"source_url": url, "checked_at": checked_at.isoformat(), "observed_deadline": "", "evidence": "", "timezone": ""}
    try:
        if not _robots_ok(url):
            return {**base, "status": "Unverified", "note": "The site's robots.txt disallows automated reading. Check the page manually."}
        final, html = _fetch(url)
        text = _text(html)
        status, deadline, ev, note = classify(text)
        tz = re.search(r"\b(UTC[+-]\d{1,2}(?::\d{2})?|AoE|Anywhere on Earth|GMT[+-]?\d*|PST|EST|CET|IST)\b", ev)
        return {**base, "source_url": final, "status": status, "observed_deadline": deadline,
                "evidence": ev[:400], "note": note + " Auto-detected: confirm on the source page before relying on it.",
                "timezone": tz.group(1) if tz else ""}
    except Exception as e:
        return {**base, "status": "Unverified", "note": f"Could not read the page ({e.__class__.__name__}: {str(e)[:120]})."}
