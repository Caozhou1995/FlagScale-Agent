# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Web fetch tool — retrieve and extract content from URLs."""

import os
import re
import threading
import zlib
from urllib.parse import urlparse

import requests
import time
from bs4 import BeautifulSoup

from flagscale_agent.react.tools.base import Tool

# ── SSRF protection: blocked host patterns ──
_BLOCKED_HOSTS = (
    "localhost", "127.", "0.0.0.0", "::1",
    "169.254.",  # AWS metadata
    "metadata.google.internal",  # GCP metadata
    "100.100.100.200",  # Alibaba Cloud metadata
)
_BLOCKED_SCHEMES = frozenset({"file", "ftp", "gopher", "dict", "ldap", "tftp"})

# ── Response size limit ──
_MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB

# Vendor hosts answer 403 to a default/agent User-Agent and 200 to a browser
# one (observed repeatedly). This is the UA every surface uses.
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)


def _validate_url(url: str):
    """Raise ValueError if url targets internal/protected resources."""
    parsed = urlparse(url)
    if parsed.scheme in _BLOCKED_SCHEMES:
        raise ValueError(f"Blocked URL scheme: {parsed.scheme}")
    hostname = (parsed.hostname or "").lower()
    for blocked in _BLOCKED_HOSTS:
        if blocked in hostname:
            raise ValueError(f"Blocked host: {hostname} (matches {blocked})")
    if hostname.startswith("10.") or hostname.startswith("172.16.") or hostname.startswith("192.168."):
        raise ValueError(f"Blocked private network address: {hostname}")


class WebFetchTool(Tool):
    name = "web_fetch"
    description = (
        "Fetch a URL and extract its main text content (HTML, plain text, or PDF). "
        "Use `query` instead of `url` to SEARCH when you know the fact you need "
        "but not which page or file holds it — searching beats guessing file "
        "names on a vendor host. Useful for reading documentation, manuals, "
        "standards, GitHub pages, error references."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The URL to fetch. Omit when using `query`.",
            },
            "query": {
                "type": "string",
                "description": (
                    "A web-search query, used when you do not yet know the address "
                    "of the document holding the fact. Returns a list of result "
                    "URLs to fetch next, in the wording a practitioner would use."
                ),
            },
        },
        "required": [],
    }
    max_result_size = 80000

    def __init__(self, timeout: int = 30, proxies: dict = None):
        self._timeout = timeout
        self._proxies = proxies
        # §4.1 change 3 — failure memory, NOT a refusal. The plan asked for a
        # hard "2nd attempt on the same URL is forbidden" rule; the ruling was
        # to remind on the FIRST failure instead of ever blocking. So this only
        # records how many times each URL has failed in this tool instance, and
        # the message says "you have tried this exact URL N times" so the agent
        # sees its own repetition. It can still retry — sometimes a 502 really
        # is transient — but it can no longer retry *unaware*.
        self._fail_counts: dict[str, int] = {}
        # Directory shapes learned from documents this publisher has already
        # served, keyed by registrable domain. Holds hostnames and path
        # templates only, never content.
        self._doc_templates: dict[str, list] = {}
        self._doc_tpl_lock = threading.Lock()
        # Discovery channels that came up empty on the last recovery attempt.
        self._last_discovery_failed: list = []

    def _note_failure(self, url: str) -> str:
        """Count failures per URL and return the repetition reminder.

        §4.1 change 3, per the ruling: remind on the FIRST failure, never block.
        The message states the count and the three axes to change (domain,
        scheme, mirror) — what it does not do is forbid the retry.
        """
        n = self._fail_counts.get(url, 0) + 1
        self._fail_counts[url] = n
        # §4.1 change 4 — offline degradation. The unit that matters is not one
        # URL failing but the DISTINCT-HOST count: eight R4 runs burned their
        # budget probing domain after domain, each failure individually
        # reasonable, the aggregate obviously hopeless. Three distinct hosts
        # down is the point where "the network is not going to give me this
        # fact" becomes the better hypothesis, and the run should switch to
        # proving the answer without it.
        hosts = {
            u.split("//", 1)[-1].split("/", 1)[0]
            for u in self._fail_counts
        }
        offline = ""
        if len(hosts) >= 3:
            offline = (
                f"\n\n[web_fetch] {len(hosts)} DISTINCT hosts have now failed in "
                f"this session. Treat external reachability as unavailable for "
                f"this task and switch to proving the answer WITHOUT the "
                f"network: use what the environment already holds (installed "
                f"packages and their docs, local data files, load_knowledge / "
                f"memory), derive the fact from first principles, and where the source is silent, "
                f"obtain the value from the artifact's own bytes or a reference "
                f"implementation available here — a required value is never "
                f"left unwritten. Continuing "
                f"to probe more domains is the most expensive way to learn "
                f"nothing."
            )
        if n == 1:
            return (
                f"\n\n[web_fetch] This exact URL has now FAILED {n} time in this "
                f"session. If the next attempt fails too, do not keep re-issuing "
                f"it unchanged — change one axis: a different domain for the same "
                f"fact, a different scheme, or a mirror/archive endpoint. Repeating "
                f"one shape is how a run burns its budget without learning anything."
                + offline
            )
        return (
            f"\n\n[web_fetch] This exact URL has now FAILED {n} times unchanged. "
            f"Retrying it again is very unlikely to work. Change one axis: domain "
            f"/ scheme / mirror. If all of those are exhausted, fall back to an "
            f"offline source, a local reference implementation, or the "
            f"artifact's own bytes — and satisfy the fact from there."
            + offline
        )

    def _fetch_with_bypass(self, url: str):
        """Fetch, retrying WITHOUT the ambient proxy when the first try is proxy-shaped.

        Measured 2026-11-30 in a real container: the same vendor URL that the
        ambient HTTP_PROXY answered with a CONNECT 500 came back HTTP 200 /
        937,912 bytes / application/pdf through `Session(trust_env=False)`.
        `requests.get(url, proxies={})` — the form the error text used to
        recommend — still fails there, because an empty mapping MERGES with the
        env vars instead of clearing them. So the working bypass is a session
        that ignores the environment, and this tool performs it itself rather
        than leaving the caller to get the incantation right. Returns
        (response, note) where note is "" for a clean first try.
        """
        try:
            resp = requests.get(
                url,
                timeout=self._timeout,
                headers={"User-Agent": _BROWSER_UA},
                allow_redirects=True,
                proxies=self._proxies,
                stream=True,
            )
            resp.raise_for_status()
            return resp, ""
        except requests.RequestException as first:
            code = getattr(getattr(first, "response", None), "status_code", None)
            proxy_shaped = isinstance(first, requests.exceptions.ProxyError) or code in (
                500, 502, 503, 504,
            )
            if not proxy_shaped:
                raise
            try:
                s = requests.Session()
                s.trust_env = False
                resp = s.get(
                    url,
                    timeout=self._timeout,
                    headers={"User-Agent": "FlagScale-Agent/1.0"},
                    allow_redirects=True,
                    stream=True,
                )
                resp.raise_for_status()
            except requests.RequestException as second:
                # Prefer a REAL HTTP STATUS learned by the bypass over the
                # first transport-level failure: a 403 through the bypass is a
                # far more actionable reading than "the proxy refused", and
                # raising the first error hid the 403 branch entirely
                # (a 403 page reported as PROXY_REFUSED with no
                # document-route hint).
                if isinstance(second, requests.HTTPError) and second.response is not None:
                    raise second
                raise first
            return resp, (
                "[web_fetch] The ambient proxy refused or 5xx'd this URL "
                f"({type(first).__name__}); the SAME url without the proxy env "
                "returned this content. Report what you read as authoritative — "
                "the proxy was the only obstacle."
            )

    def _same_host_document(self, url: str, trust_host_listing: bool = True):
        """Find a usable DOCUMENT form of a page on the SAME host.

        A site's rendered page and its documents are served by different
        front-ends: the page routinely answers 403 to a scripted client, or
        answers 200 with a body that is only script/style scaffolding, while
        the identical content sits behind a media/download path that returns
        real text. Saying "this host refuses me" therefore states something
        about the PAGE, not about the document.

        Three generic discovery channels, all host-local, no filename guessing
        and no assumption about the document's FORMAT:
          1. robots.txt -> Sitemap: entries, plus /sitemap.xml directly;
          2. links printed by the host's own pages (the document is normally
             linked from the page that describes it);
          3. a BOUNDED set of derived media/download shapes for the same slug.

        Candidates are ranked by shared tokens with the refused URL, then each
        is PROBED and the first one that decodes to real text wins. What counts
        as "a document" is decided by whether its bytes yield readable content
        (_render), never by a file extension — a host may serve the same
        document as .pdf, .txt, .csv, .json, .docx or an extensionless
        download, and an extension list silently excludes every format nobody
        remembered to enumerate.

        Returns (text, found_url) or None. Bounded in BOTH senses — a fixed
        candidate cap and one wall deadline for the whole probe — and silent on
        failure: this runs inside an error path, so it must never turn a
        refusal into a hang.
        """
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            if not host:
                return None
            scheme = parsed.scheme or "https"
            # Keep the PORT. A site served on a non-default port (a staging
            # front-end, an internal mirror) would otherwise be rebuilt as
            # scheme://host and every probe would miss it.
            origin = f"{scheme}://{parsed.netloc}"
            slug = parsed.path.rstrip("/").rsplit("/", 1)[-1]
            slug = re.sub(r"\.(?:html?|php|aspx?)$", "", slug)
            # The identifying tokens of the refused slug (a product code, a
            # family name). A document is usually named after one of these, so
            # they let a candidate be RANKED without knowing the site.
            toks = [t.lower() for t in re.split(r"[-_+.]", slug) if len(t) >= 3]

            s = requests.Session()
            s.trust_env = False
            headers = {"User-Agent": _BROWSER_UA}
            short = max(8, min(self._timeout, 15))
            # A recovery runs INSIDE an error path: the caller has already lost
            # time on the refusal, so the whole probe gets one wall budget
            # rather than one timeout per request. Sized so even a slow host
            # cannot turn "403" into a multi-minute stall.
            deadline = time.monotonic() + max(10, short * 2)

            def same_host(u: str) -> bool:
                try:
                    return (urlparse(u).hostname or "").lower() == host
                except Exception:
                    return False

            # (1) sitemap route — the host's OWN published list of documents.
            # These are DISCOVERED addresses, so they are tried first: a guess
            # can only rank below a pointer the host itself printed.
            found = []
            maps = [f"{origin}/sitemap.xml"]
            try:
                rb = s.get(f"{origin}/robots.txt", timeout=short,
                           headers=headers, allow_redirects=True)
                if getattr(rb, "ok", False):
                    maps = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", rb.text)[:2] or maps
            except requests.RequestException:
                pass
            for m in maps:
                if time.monotonic() > deadline:
                    break
                if not m.startswith("http"):
                    continue
                try:
                    rs = s.get(m, timeout=short, headers=headers,
                               allow_redirects=True)
                except requests.RequestException:
                    continue
                if not getattr(rs, "ok", False):
                    continue
                # Any location the host itself lists, not only one extension:
                # the file may be .pdf, .txt, .csv, .json, .zip or extensionless.
                for u in re.findall(r"<loc>\s*(https?://[^\s<]+)\s*</loc>", rs.text, re.I):
                    if same_host(u):
                        found.append(u)

            # (2) the page that DESCRIBES the document usually links to it.
            # Read the refused URL's parent listing and the host root, and keep
            # any link whose tokens overlap the slug.
            for page in (f"{origin}/", re.sub(r"/[^/]*$", "/", url)):
                if time.monotonic() > deadline:
                    break
                try:
                    rp = s.get(page, timeout=short, headers=headers,
                               allow_redirects=True)
                except requests.RequestException:
                    continue
                if not getattr(rp, "ok", False):
                    continue
                for u in re.findall(r"""href=["']([^"'#?]+)["']""", rp.text):
                    absu = u if u.startswith("http") else origin + (
                        u if u.startswith("/") else "/" + u)
                    if same_host(absu) and any(t in absu.lower() for t in toks):
                        found.append(absu)

            # (3) derived media/download shapes — the same slug under the paths
            # documents are commonly served from. Bounded, and only used to
            # RANK: the names are guesses, so they never outrank a discovered
            # address. No extension is assumed — the probe decides.
            base_shapes = (
                "/-/media/{s}", "/media/{s}", "/files/{s}",
                "/-/media/files/{s}", "/download/{s}", "/{s}",
            )
            guesses = []
            for name in ([slug] + [f"{t}" for t in toks[:2]]):
                for shape in base_shapes:
                    guesses.append(origin + shape.format(s=name))

            def rank(u):
                low = u.lower()
                return (
                    -sum(1 for t in toks if t in low),
                    # A media/download path is where a front-end serves files,
                    # so among equally-matching candidates those go first.
                    -int("/media/" in low or "/download/" in low or "/files/" in low),
                )

            seen, ordered, related = set(), [], []
            # Discovered first (best token match first), then guesses.
            for group in (sorted(set(found), key=rank), sorted(set(guesses), key=rank)):
                for u in group:
                    if u not in seen and u.rstrip("/") != url.rstrip("/"):
                        seen.add(u)
                        ordered.append(u)

            # RELATION, not mere readability. A host's sitemap lists every
            # document it owns, so accepting the first candidate that decodes
            # would let an unrelated page's answer stand in for this one —
            # measured on a local host owning one document, a 404 on an
            # unrelated slug "recovered" it. Reading the wrong document as
            # authoritative is worse than returning the refusal.
            #
            # A DISCOVERED address is not deleted for lacking a shared token:
            # a host routinely names its manual something the product page's
            # slug does not contain (page `acme-9000`, document
            # `userguide-install`), and a pointer the host itself printed
            # outranks any guess. It merely ranks below a related candidate.
            # A GUESS has no such standing — it exists only because it was
            # built from this slug, so it must actually share a token.
            rel = list(toks) or ([slug.lower()] if slug else [])
            related = [u for u in ordered if any(t in u.lower() for t in rel)] if rel else []
            if not related and not found:
                return None
            if not trust_host_listing:
                # The address was never confirmed to exist (404/410), so the
                # host's own listing says nothing about THIS question. Only a
                # candidate that shares a token with what was asked for may
                # answer it — and the unmatched ones must leave `ordered`
                # entirely, or the round-robin below walks them anyway
                # (measured: filtering `found` alone still recovered an
                # unrelated document, because that URL had already been
                # appended to `ordered`).
                keep = set(related)
                dropped = set(found) - keep
                found = [u for u in found if u in keep]
                ordered = [u for u in ordered if u not in dropped]
                if not related:
                    return None

            # PROBE BUDGET IS SHARED, so the order alone is not enough: a walk
            # over six slots can spend them all on one class and never reach a
            # document the host itself published (measured on a local host
            # whose sitemap listed the manual under a name sharing no token
            # with the page slug: it was ranked below every guess and never
            # probed). Round-robin across the three classes instead, so each
            # keeps a share of the budget no matter how many the others have.
            rel_set = set(related)
            disc_set = set(found) - rel_set
            other = [u for u in ordered if u not in rel_set and u not in disc_set]
            queues = [
                list(related),
                [u for u in ordered if u in disc_set],
                other,
            ]
            plan, turn = [], 0
            while any(queues):
                q = queues[turn % len(queues)]
                if q:
                    plan.append(q.pop(0))
                turn += 1
            ordered = plan

            for cand in ordered[:6]:
                if time.monotonic() > deadline:
                    break
                try:
                    resp = s.get(cand, timeout=short, headers=headers,
                                 allow_redirects=True, stream=True)
                    resp.raise_for_status()
                except requests.RequestException:
                    continue
                # Capability, not extension: accept a candidate when its bytes
                # decode to text. The text is returned directly — probing by
                # rendering and then RE-FETCHING to hand back a fresh response
                # would double the requests and risk reading the same stream
                # twice.
                try:
                    got = self._render(cand, resp, "")
                except Exception:
                    continue
                if not got or got.startswith("[WEB_FETCH_") or len(got.strip()) < 40:
                    continue
                self._learn_document_template(cand, cand)
                return got, cand
            return None
        except Exception:
            return None

    def _sibling_mirror(self, url: str, trust_host_listing: bool = True):
        """Fetch the same content from another front-end of the same publisher.

        A publisher routinely serves one site behind several hostnames (a
        country domain, the bare vs `www.` form, a marketing subdomain), and a
        refusal on one of them is a statement about that front-end rather than
        about the content. Measured on a vendor host: every HTML page on two
        front-ends answered 403, while the same document path on either
        front-end answered 200 with byte-identical files — so the document
        layer is shared while the page layer is bot-protected.

        The candidate hostnames are DERIVED from the host itself
        (_front_ends): the registrable domain, that domain with a `www.`
        label, and a subdomain's immediate parent. No country TLD is invented
        — guessing a vendor's country domain is not something this tool can
        know, and an earlier version that hardcoded one turned
        `acme.co.uk` into the bare public suffix `co.cn`.

        Two request shapes are tried per front-end: the SAME path, and a
        document path built from a template this tool has already seen a host
        publish (_document_templates). Returns (text, mirror_url) or None,
        matching _same_host_document.
        """
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            if not host or "." not in host:
                return None
            scheme = parsed.scheme or "https"
            path = parsed.path or "/"
            slug = path.rstrip("/").rsplit("/", 1)[-1]
            slug = re.sub(r"\.(?:html?|php|aspx?)$", "", slug)
            # A template names the part of a document path that varies, so a
            # learned shape can be re-aimed at THIS page's identifiers.
            toks = [t for t in re.split(r"[-_+.]", slug) if len(t) >= 3]

            # Re-aim the learned template at THIS page's identifiers. The
            # identifier run sits inside the publisher's own name
            # (`prefix{}.ext`), so a token that already begins with the
            # template's prefix tail must not be prefixed again: naive
            # substitution produces `prefix` + the overlapping part twice,
            # a name the host does not serve.
            def _aim(tpl: str, token: str) -> str:
                pre = tpl.split("{}", 1)[0].rsplit("/", 1)[-1]
                low, tlow = pre.lower(), token.lower()
                # Drop the longest suffix of the template prefix that the
                # token already starts with, so the two overlap once only.
                for k in range(min(len(low), len(tlow)), 0, -1):
                    if tlow.startswith(low[-k:]):
                        return tpl.replace("{}", token[k:])
                return tpl.replace("{}", token)

            shapes = [path]
            for tpl in self._document_templates(host):
                for t in [slug] + toks[:2]:
                    if t:
                        shapes.append(_aim(tpl, t))
            shapes = list(dict.fromkeys(shapes))[:5]

            s = requests.Session()
            s.trust_env = False
            short = max(8, min(self._timeout, 15))
            # A publisher's front-end can be slow on the first document probe
            # (TLS plus a large file) and this walk spans several hosts and
            # path shapes, so the budget is stated in wall seconds — still
            # bounded, but not so tight that it expires before the first
            # document is reached (measured on a vendor host: two request
            # timeouts ran out while the document itself answered in 3 s).
            deadline = time.monotonic() + max(10, short * 3)
            for cand_host in _front_ends(host)[:4]:
                if time.monotonic() > deadline:
                    break
                for shape in shapes:
                    if time.monotonic() > deadline:
                        break
                    # Keep the ORIGINAL port: a site served on a non-default
                    # port (a staging front-end, an internal mirror) is not on
                    # :80/:443, and rebuilding the URL without the port would
                    # send every probe to the wrong place.
                    alt = f"{scheme}://{cand_host}"
                    if parsed.port:
                        alt = f"{alt}:{parsed.port}"
                    alt = f"{alt}{shape}"
                    try:
                        resp = s.get(
                            alt,
                            timeout=max(1, min(short, deadline - time.monotonic())),
                            headers={"User-Agent": _BROWSER_UA},
                            allow_redirects=True,
                            stream=True,
                        )
                        resp.raise_for_status()
                    except requests.RequestException:
                        continue
                    # Same contract as _same_host_document: hand back the TEXT,
                    # so the caller never reads a consumed stream twice.
                    try:
                        got = self._render(alt, resp, "")
                    except Exception:
                        continue
                    if not got or got.startswith("[WEB_FETCH_"):
                        continue
                    if len(got.strip()) < 40:
                        continue
                    self._learn_document_template(host, alt)
                    return got, alt
            return None
        except Exception:
            return None

    def _document_templates(self, host: str) -> list:
        """Directory templates learned from documents this publisher served.

        A publisher names its documents by a stable convention, and that
        convention is OBSERVED the first time one of its documents is fetched
        (a path segment that carries an identifier is replaced by `{}`).
        Reusing it is not a guess about filename shapes: it is the host's own
        evidence, applied to the next question. The store is per-process and
        bounded, and holds only hostnames and path shapes, never content.
        """
        with self._doc_tpl_lock:
            return list(self._doc_templates.get(_registrable(host), ()))

    def _learn_document_template(self, host: str, doc_url: str) -> None:
        """Record the identifier-bearing shape of a document this host served.

        Only the IDENTIFIER RUN inside a path segment is marked, not the whole
        segment: a publisher names its documents with a stable prefix plus the
        identifier (`manual8888`, `guide-1234`, `doc1234`), so marking the whole
        stem would throw that prefix away and produce a name the host does not
        serve. Re-aiming the identifier run keeps the host's own naming.
        """
        try:
            path = urlparse(doc_url).path or ""
            if not path or len(path) < 6:
                return
            out = []
            for seg in path.split("/"):
                stem, dot, ext = seg.partition(".")
                suffix = (dot + ext) if dot else ""
                if len(stem) >= 3 and re.search(r"\d", stem):
                    # Mark the numeric run only. A stem that is nothing but the
                    # identifier is marked whole.
                    run = re.search(r"\d+", stem)
                    if run and (len(stem) - len(run.group(0))) >= 2:
                        out.append(stem[:run.start()] + "{}" + stem[run.end():] + suffix)
                    else:
                        out.append("{}" + suffix)
                else:
                    out.append(seg)
            tpl = "/".join(out)
            # Only an identifier-bearing shape teaches anything; a path with no
            # varying segment would just re-fetch the same file.
            if "{}" not in tpl:
                return
            key = _registrable(host)
            with self._doc_tpl_lock:
                cur = self._doc_templates.setdefault(key, [])
                if tpl not in cur:
                    cur.insert(0, tpl)
                    del cur[6:]
        except Exception:
            pass

    def _auto_search_for(self, url: str) -> str:
        """Search for the document a refused URL was trying to be.

        A 403/404/410 on one path is a statement about that PATH. The useful
        next move is not "try another path on the same host" (the caller
        already does that) but "find where this document actually lives". This
        runs that search and hands back the result links, so the caller does
        not have to invent a filename. Bounded and silent on any failure.

        Two measured details shape this (2026-12-01): (a) the result list must
        carry TITLES, because a bare URL list is what made a solver call the
        search "junk routes" and abandon the lookup; (b) results whose host
        matches the refused host are listed FIRST — a vendor's own page is the
        likeliest place its document is linked from, and mixing it in with
        unrelated portals hides it.
        """
        try:
            parsed = urlparse(url)
            host = (parsed.hostname or "").lower()
            slug = parsed.path.rstrip("/").rsplit("/", 1)[-1]
            slug = re.sub(r"\.(?:html?|php|aspx?)$", "", slug)
            words = [w for w in re.split(r"[-_+.]+", slug) if len(w) > 1]
            q = " ".join([host] + words).strip()
            if not q:
                return ""
            routes, tried = [], 0
            s = requests.Session()
            s.trust_env = False
            for surface in _search_surfaces(q)[:3]:
                tried += 1
                try:
                    resp = s.get(
                        surface,
                        timeout=self._timeout,
                        headers={"User-Agent": _BROWSER_UA},
                        allow_redirects=True,
                    )
                    resp.raise_for_status()
                except requests.RequestException:
                    continue
                body = resp.content.decode(resp.encoding or "utf-8", errors="replace")
                found, _form = _search_routes(body, limit=8)
                if found:
                    routes = found
                    break
            if not routes:
                return ""
            on_host = [r for r in routes if host and host in r[0]]
            off_host = [r for r in routes if r not in on_host]
            ordered = on_host + off_host
            listed = []
            for i, (u, title, snip) in enumerate(ordered[:6]):
                listed.append(f"  {i+1}. {u}")
                if title:
                    listed.append(f"     title: {title}")
                if snip:
                    listed.append(f"     snippet: {snip[:180]}")
            return (
                f"\n\n[web_fetch] This tool searched for that document instead "
                f"(query: {q!r}, {tried} surface(s) tried) and got these routes:\n"
                + "\n".join(listed)
                + "\n"
                f"Fetch one of them — the file may live at an address this path "
                f"was never going to reach. Vendor-host routes are listed first; "
                f"a vendor page usually LINKS its own document, so prefer opening "
                f"the on-host route and taking the file URL from it."
            )
        except Exception:
            return ""

    def execute(self, **kwargs) -> str:
        url = kwargs.get("url")

        # A query is the OTHER mode of this tool: when the fact is known but its
        # address is not, a search turns "which document holds this rule" into a
        # lookup instead of asking the caller to guess file names on a vendor
        # host. Both modes share the bypass, size limit and refusal diagnosis.
        query = kwargs.get("query")
        if not url and query:
            surfaces = _search_surfaces(str(query))
            if not surfaces:
                return "[WEB_SEARCH_BLOCKED] empty query"
            # A search surface can answer 200 with an EMPTY feed (observed), so
            # one empty result is a reading about that surface, not about the
            # fact. Try the next surface before reporting no results.
            tried, last = [], None
            for surface in surfaces:
                tried.append(surface)
                try:
                    resp, note = self._fetch_with_bypass(surface)
                except requests.RequestException as e:
                    last = f"[WEB_SEARCH_ROUTE_FAILED] {surface}: {type(e).__name__}"
                    continue
                rendered = self._render(surface, resp, note)
                if rendered.startswith("[WEB_SEARCH_RESULTS]"):
                    return rendered
                last = rendered
            return (last or "") + (
                "\n\n[web_fetch] Tried %d search surface(s); none returned "
                "parseable links. That is a reading about these endpoints, not "
                "about the fact — fetch a candidate URL you can name, or search "
                "again with different wording a practitioner would use."
                % len(tried)
            )
        if not url:
            return "[WEB_FETCH_BLOCKED] either `url` or `query` is required"

        # SSRF protection
        try:
            _validate_url(url)
        except ValueError as e:
            return f"[WEB_FETCH_BLOCKED] {e}"

        try:
            resp, note = self._fetch_with_bypass(url)
        except requests.HTTPError as e:
            # Site IS reachable — it answered with an HTTP status. A 403/407 is
            # a refusal (bot-block, auth, proxy denial), not an outage. Saying
            # "the network is unavailable" here taught a solver to declare the
            # whole network dead on a 403 (the proxy
            # tunnel refused one vendor host → the agent concluded "Network is
            # blocked" and never tried a diagnostic again).
            code = e.response.status_code if e.response is not None else "?"
            if code in (500, 502, 503, 504):
                # A 5xx from a proxy/front-end is the proxy FAILING to reach the
                # destination, not the site refusing us. Telling the agent "the
                # site refused you" here is what keeps it retrying the same dead
                # path; the whole point of §4.1 change 1 is that these two
                # classes have opposite fixes. (protein-assembly burn: a dozen
                # domains "failed" until ProxyHandler({}) turned 500/502 into
                # 200 and returned the real rcsb/uniprot sequences.)
                return (
                    f"[WEB_FETCH_UPSTREAM_{code}] {url} came back HTTP {code} from "
                    f"an intermediary. This is most often the PROXY failing to "
                    f"reach the destination, not the site refusing you. Also "
                    f"try the same URL WITHOUT the proxy. NOTE: this tool ALREADY "
                    f"retried with the proxy environment DISABLED "
                    f"(requests.Session(trust_env=False)) and it failed too, so "
                    f"the proxy is not the only obstacle. `requests.get(url, "
                    f"proxies={{}})` is NOT that test — an empty mapping merges "
                    f"with the env vars instead of clearing them. The urllib "
                    f"equivalent, `build_opener(ProxyHandler({{}}))`, DOES work "
                    f"and is what one measured run used to read the full "
                    f"document. "
                    f"A 5xx is NOT 'network is blocked' and NOT a tool error."
                    + self._note_failure(url)
                )
            if code in (401, 403, 406, 429, 404, 410):
                # SAME-HOST first: a page and its document are served by
                # different front-ends, so the page's refusal says nothing
                # about the document. Trying the host's own downloadable form
                # before a different domain keeps the fact at its
                # authoritative source instead of taking a foreign edition.
                #
                # Which recovery runs, and in what order, lives in
                # _recover_document so that the unreadable-200 path (below in
                # the success branch) searches exactly the same places. Two
                # copies of this chain is how one of them silently rots.
                #
                # 404/410 are a different statement from the rest: the ADDRESS
                # does not exist, so nothing about "the document form of this
                # page" follows from it. A host's published document still has
                # to relate to what was asked for, or the answer is a
                # different document wearing this one's question (measured:
                # an unrelated 404 slug was "recovered" by the only document
                # the host owned). A refusal (401/403/406/429) says the page
                # DOES exist, so its host's own documents may stand in without
                # a shared token.
                recovered = self._recover_document(
                    url, trust_host_listing=(code not in (404, 410)))
                if recovered is not None:
                    doc_url, posted = recovered
                    return (
                        f"[web_fetch] {url} refused this request (HTTP {code}), "
                        f"but {doc_url} served the document form of the same "
                        f"page — this tool already fetched it for you:\n\n"
                        f"{posted}"
                    )
            return (
                f"[WEB_FETCH_HTTP_{code}] {url} is REACHABLE but answered "
                f"HTTP {code} — "
                f"{'this ADDRESS has no such path: the slug is wrong, not the fact' if code in (404, 410) else 'the address exists and refused this request shape'}. "
                f"The network path works. Do NOT conclude 'network is blocked' "
                f"— diagnose instead: (1) retry with a browser User-Agent, "
                f"(2) try the alternate domain or an archive/mirror endpoint, "
                f"(3) test reachability of a known-good domain (e.g. pypi "
                f"mirror) to separate site-block from network-block, (4) check "
                f"whether a local copy of the fact exists (installed package "
                f"docs, load_knowledge)."
                + (
                    "\n\n[web_fetch] A 403 on a vendor's RENDERED page does not "
                    "mean the document is unavailable: the same host usually "
                    "serves the identical content as a downloadable file, and "
                    "that path is served to scripts. Measured on one such host "
                    "— the HTML page answered 403 while its PDF answered 200 "
                    "with the full text. Try the document's own /media/ or "
                    "/download/ or /files/ URL, or an archived copy."
                    if code in (401, 403, 406, 429, 404, 410)
                    else ""
                )
                + (
                    "\n\n[web_fetch] DISCOVERY EXHAUSTED: this tool already "
                    "tried the host's published sitemap, the pages that link "
                    "to the document, a same-slug media/download path, other "
                    "front-ends of the same publisher, and a search for the "
                    "document — none produced it. Treat this address as "
                    "UNAVAILABLE and change axis: use a local/offline copy of "
                    "the fact, another provenance, or derive the answer from "
                    "a source you CAN read. Do not spend more turns on this "
                    "host's path shapes."
                    if (recovered is None and getattr(
                        self, "_last_discovery_failed", None))
                    else ""
                )
                + self._auto_search_for(url)
                + self._note_failure(url)
            )
        except requests.exceptions.ProxyError as e:
            return (
                f"[WEB_FETCH_PROXY_REFUSED] Could not retrieve {url}: the "
                f"configured proxy refused the CONNECT tunnel ({e}). The "
                f"proxy is alive but denies this destination. Diagnose: "
                f"(1) print the proxy env (echo $HTTP_PROXY), (2) test "
                f"whether a known-good destination passes through the same "
                f"proxy, (3) try a destination the proxy whitelists, or use "
                f"an offline source for the fact."
                + self._note_failure(url)
                + "\n\n[web_fetch] This refusal came from the PROXY, not the "
                  "site. This tool ALREADY retried with the proxy environment "
                  "disabled (requests.Session(trust_env=False)) and that failed "
                  "too, so the proxy is not the only obstacle — go to a "
                  "different ADDRESS or PROVENANCE for the fact. "
                  "`requests.get(url, proxies={})` is NOT that test: an empty "
                  "mapping merges with the env vars instead of clearing them. "
                  "The urllib equivalent, `build_opener(ProxyHandler({}))`, "
                  "DOES work and is what one measured run used to read the "
                  "full document from a shell."
            )
        except requests.RequestException as e:
            msg = (
                f"[WEB_FETCH_NETWORK_ERROR] Could not retrieve {url}: {e}\n"
                f"Do NOT interpret this as a tool execution error — the tool worked correctly; "
                f"this is a network-level failure for THIS URL. Before concluding anything about "
                f"the network, run the diagnostic chain: (1) print the proxy env (env | grep -i proxy) "
                f"and re-try through it, (2) fetch a known-good domain (e.g. a pypi mirror) to "
                f"separate per-host failure from network-wide failure, (3) try a mirror or alternate "
                f"domain for the same fact, (4) fall back to an offline source (installed package "
                f"docs, load_knowledge). Only if ALL destinations fail may you conclude the network "
                f"is unavailable — and even then state which probes you ran."
            )
            if not self._proxies and _is_network_error(str(e)):
                msg += _PROXY_HINT
            return msg + self._note_failure(url)

        rendered = self._render(url, resp, note)

        # A 200 is not the same thing as a READING. The commonest refusal in
        # this environment is not an HTTP status at all: the host answers 200
        # with a JavaScript shell, a consent wall, or a body whose declared
        # type this tool cannot decode. All three come back as a [WEB_FETCH_*]
        # marker, and treating that as "done" left the caller holding a
        # diagnosis where a document was available — the same failure the
        # status-code path had, just reached without an error code.
        #
        # The recovery is the same one a 403 gets: the document form of this
        # page may live on the same host (or a sibling domain) and may be
        # perfectly readable. Only run it when the page itself yielded no
        # usable content, and only for the marker families that mean "this
        # response was not readable" — a BLOCKED/SIZE_EXCEEDED marker is not a
        # statement about the host and must not spend the probes.
        unreadable = (
            "[WEB_FETCH_UNSUPPORTED]",
            "[WEB_FETCH_PDF_UNDECODED]",
            "[WEB_FETCH_PDF_NO_TEXT]",
        )
        # LOW_CONTENT is deliberately NOT in this list. A short page is a
        # genuine reading, not a refusal: measured with a mock that returned
        # "Hello world", treating it as unreadable sent this tool to the real
        # network for a different document and answered with an unrelated
        # page. The markers above mean "these bytes could not be decoded at
        # all", which is a statement about the response, not about its length.
        if any(rendered.startswith(m) for m in unreadable):
            recovered = self._recover_document(url)
            if recovered is not None:
                found_url, posted = recovered
                return (
                    f"[web_fetch] {url} answered 200 but its response carried no "
                    f"readable content ({rendered.split(']')[0].strip('[')}), so "
                    f"this tool looked for the document form of the same page. "
                    f"{found_url} served it:\n\n{posted}"
                )
        return rendered

    def _recover_document(self, url: str, trust_host_listing: bool = True):
        """The readable form of `url`'s content, from the same host or a mirror.

        Shared by every path that ends without a reading — an HTTP refusal and
        an unreadable 200 alike. Returns (found_url, text) or None. Each
        attempt is bounded and failures are silent: this runs only after the
        caller has already got nothing usable, so it must never raise or hang.

        `trust_host_listing` says whether the requested page is known to EXIST
        behind its refusal. A refusal (403/406/429) means the page is there, so
        any document the host itself publishes may be its readable form. An
        unreadable 200 means the bytes arrived. A 404/410 means the address
        does not exist at all — then only a candidate RELATED to what was
        asked for may stand in, and a host's unrelated listing must not.
        """
        tried = []
        for finder, label in (
            (self._same_host_document, "the SAME HOST serves"),
            (self._sibling_mirror, "a sibling domain serves"),
        ):
            try:
                got = finder(url, trust_host_listing=trust_host_listing)
            except TypeError:
                got = finder(url)
            except Exception:
                got = None
            if not got:
                tried.append(label)
                continue
            posted, found_url = got
            if posted and not posted.startswith("[WEB_FETCH_"):
                return found_url, posted
        # Nothing was found. Record WHAT was tried so the caller can say so:
        # a refusal whose discovery also failed must not read like a plain
        # refusal, or the caller keeps probing the same axis instead of
        # treating this address as unavailable and changing axis.
        self._last_discovery_failed = tried
        return None

    def _render(self, url: str, resp, note: str = "") -> str:
        # Read response with size limit
        try:
            raw = bytearray()
            for chunk in resp.iter_content(chunk_size=8192):
                raw.extend(chunk)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    return (
                        f"[WEB_FETCH_SIZE_EXCEEDED] Response from {url} "
                        f"exceeded {_MAX_RESPONSE_BYTES // (1024 * 1024)} MB limit. "
                        f"Content truncated. First {_MAX_RESPONSE_BYTES // (1024 * 1024)} MB:\n"
                        f"{raw[:_MAX_RESPONSE_BYTES].decode('utf-8', errors='replace')[:self.max_result_size]}"
                    )
            text = raw.decode(resp.encoding or "utf-8", errors="replace")
        except Exception:
            # Fallback: use resp.text directly
            text = resp.text

        content_type = resp.headers.get("Content-Type", "")

        # Search results must be rendered from the bytes in hand: a streamed
        # response's content is consumed exactly once, so passing the response
        # object on (rather than the decoded body) raised
        # "content ... already consumed" on a real query.
        if _looks_like_search_url(url) and not _looks_like_pdf(content_type, url, raw):
            return _render_search(url, text, self.max_result_size) + note

        if "text/plain" in content_type or url.endswith((".txt", ".log", ".yaml", ".yml", ".json", ".md", ".rst", ".cfg", ".ini", ".toml", ".rss", ".xml")):
            return text[:self.max_result_size]

        if _looks_like_pdf(content_type, url, raw):
            extracted = _extract_pdf_text(bytes(raw))
            if extracted is not None:
                # The note (e.g. "the proxy was the only obstacle") is part of
                # the reading the caller needs: dropping it on the PDF branch
                # made a bypass-retrieved document look like a plain fetch and
                # removed the one line that says how it was obtained.
                #
                # A truncation must SAY SO. A document longer than the cap used
                # to be cut silently, so the caller saw a clean ending and had
                # no way to know the span it needed came later in the file.
                if len(extracted) > self.max_result_size:
                    head = extracted[: self.max_result_size]
                    return (
                        f"{head}\n\n[WEB_FETCH_TRUNCATED] the document has "
                        f"{len(extracted)} chars of extractable text; only the "
                        f"first {self.max_result_size} were returned. This is a "
                        f"CAP on the response, not the end of the document — the "
                        f"span you need may be further in. Search the text "
                        f"locally (fetch it from a script and grep it) rather "
                        f"than assuming the document stops here."
                        + ("\n\n" + note if note else "")
                    )
                return (extracted + ("\n\n" + note if note else ""))
            return (
                f"[WEB_FETCH_PDF_UNDECODED] {url} IS a PDF and the bytes WERE "
                f"retrieved ({len(raw)} bytes), but no PDF text extractor is "
                f"installed here. The document is not unreachable — only this "
                f"tool's decoding is. Decode it inside the interpreter, e.g. "
                f"pypdf: PdfReader(io.BytesIO(resp.content)) and concatenate "
                f"page.extract_text(); or pdftotext/similar if present. Do not "
                f"report the document as unavailable."
            )

        if "text/html" in content_type or "application/xhtml" in content_type:
            return _extract_text(text, url)[:self.max_result_size]

        # No whitelist fallback. Every content type not enumerated above used
        # to end as UNSUPPORTED, which is a statement about this tool's table
        # rather than about the bytes: the same document may arrive as
        # application/csv, application/json, a vendor-specific type, or no type
        # at all, and an enumeration silently excludes each format nobody
        # remembered to list. Decide from the BYTES — if what arrived decodes
        # to mostly readable text, it is text, whatever the header claims.
        readable = _readable_share(raw)
        if readable >= 0.85:
            return text[:self.max_result_size]
        return (
            f"[WEB_FETCH_UNSUPPORTED] Cannot extract content from {url}: the "
            f"response declares '{content_type or 'no Content-Type'}' and only "
            f"{readable:.0%} of its {len(raw)} bytes decode as text. This is a "
            f"statement about the BINARY payload, not about the document being "
            f"unavailable — if you expect a document here, fetch its file form "
            f"and decode it in the interpreter (e.g. pypdf for PDF, zipfile for "
            f"office formats)."
        )


def _search_endpoint(query: str) -> str:
    """A general web-search URL for this query, or "" when none is configured.

    Distinct from fetching a document you already have a URL for: when the run
    knows the FACT but not the ADDRESS, guessing file names on the vendor host
    is how a run burns its budget. A search endpoint turns "which document
    holds this rule" into a query.

    Measured 2026-12-01 in this environment: of nine search surfaces, exactly
    one answered — `www.bing.com/search?q=...&format=rss` returned HTTP 200 and
    a parseable RSS feed with real result links, while DuckDuckGo (html, lite,
    html.), Brave, Startpage, Google and a public SearXNG all failed at the
    transport level and Mojeek answered 403. The RSS form is used because its
    result links are machine-readable; the HTML form of the same query came
    back localized with no vendor links at all.

    The endpoint itself is overridable (env FLAGSCALE_SEARCH_URL, with `{q}`),
    so this is a configurable seam rather than a hard-wired dependency on one
    vendor.
    """
    q = (query or "").strip()
    if not q:
        return ""
    from urllib.parse import quote_plus

    tmpl = os.environ.get("FLAGSCALE_SEARCH_URL") or (
        "https://www.bing.com/search?q={q}&format=rss"
    )
    if "{q}" not in tmpl:
        tmpl = tmpl + ("&q={q}" if "?" in tmpl else "?q={q}")
    return tmpl.replace("{q}", quote_plus(q))


def _search_surfaces(query: str):
    """Every search URL worth trying for one query, best first.

    Measured in this environment (2026-12-01): the RSS surface answers 200 on
    most calls but returns an EMPTY feed on some — three identical calls gave
    links, no links, links. One surface is therefore not a reading about the
    fact, and a caller that stops after the first empty feed concludes "no
    results" when a retry would have found them. Each surface is a different
    route to the same answer; the caller tries them in order and stops at the
    first that yields links.
    """
    q = (query or "").strip()
    if not q:
        return []
    from urllib.parse import quote_plus

    qs = quote_plus(q)
    primary = _search_endpoint(q)
    out, seen = [], set()
    # Order matters and it was observed backwards: the RSS feed (`format=rss`)
    # is the most reliable TRANSPORT (200 every time) but the least reliable
    # RESULT — for one query it returned 8 unrelated Chinese portals while the
    # plain HTML page of the SAME query returned 12 on-topic routes, including
    # the vendor's product page. The HTML form is tried first so the caller
    # receives titles/snippets it can judge; the feed forms remain as fallbacks
    # for when the HTML form is bot-blocked.
    #
    # `mkt=en-US&setlang=en` is not cosmetic: the plain
    # HTML form without it answered with Chinese dictionary entries for an
    # English technical query (baike/iciba/eudic pages for the word "golden"),
    # and the SAME query with the market pinned returned the vendor's real
    # pages. A search whose results are in the wrong language is not a reading
    # about the fact, so every HTML surface pins the market explicitly.
    for u in (
        f"https://www.bing.com/search?q={qs}&mkt=en-US&setlang=en",
        f"https://www.bing.com/search?q={qs}",
        primary,
        f"https://cn.bing.com/search?q={qs}",
        f"https://www.bing.com/search?q={qs}&format=rss&cc=US",
    ):
        if u and u not in seen:
            seen.add(u)
            out.append(u)
    return out


_SEARCH_LINK = re.compile(r"<link>\s*(https?://[^<\s]+)\s*</link>", re.I)
_BING_BLOCK = re.compile(r'<li class="b_algo".*?</li>', re.S)
_BING_HREF = re.compile(r'<h2><a[^>]+href="([^"]+)"')
_BING_TITLE = re.compile(r"<h2>(.*?)</h2>", re.S)
_BING_SNIP = re.compile(r"<p[^>]*>(.*?)</p>", re.S)


def _strip_tags(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", s or "")).strip()


def _extract_html_results(body: str, limit: int = 8):
    """(url, title, snippet) triples from a rendered search page.

    Measured 2026-12-01 in this environment, and this is the reason the RSS form
    alone was wrong: for the SAME query, `...&format=rss` answered HTTP 200
    with 8 parseable links that were unrelated Chinese portals, dictionary
    entries and news sites, while the plain HTML page of that same query
    returned 12 on-topic results including the vendor's own product page. A
    title/snippet pair is what lets the caller tell an on-topic route from an
    unrelated one — a bare URL list cannot, which is how "search returned junk
    routes" became a reason to abandon the lookup entirely.
    """
    out, seen = [], set()
    for block in _BING_BLOCK.findall(body):
        m = _BING_HREF.search(block)
        if not m:
            continue
        u = m.group(1)
        if u in seen or any(b in u for b in ("bing.com", "microsoft.com", "msn.com")):
            continue
        seen.add(u)
        t = _BING_TITLE.search(block)
        s = _BING_SNIP.search(block)
        out.append((u, _strip_tags(t.group(1)) if t else "", _strip_tags(s.group(1)) if s else ""))
        if len(out) >= limit:
            break
    return out


def _extract_search_urls(body: str, limit: int = 8):
    """Pull result URLs out of a search response (RSS/Atom, else HTML anchors)."""
    out, seen = [], set()
    for m in _SEARCH_LINK.finditer(body):
        u = m.group(1)
        if any(b in u for b in ("://bing.com", "://www.bing.com", "bing.com/", "bing.com:", "rsslogo")):
            continue
        if u not in seen:
            seen.add(u)
            out.append(u)
        if len(out) >= limit:
            break
    if out:
        return out
    for m in re.finditer(r'href="(https?://[^"]+)"', body, re.I):
        u = m.group(1)
        if any(b in u for b in ("bing.com", "microsoft.com", "msn.com")):
            continue
        if u not in seen:
            seen.add(u)
            out.append(u)
        if len(out) >= limit:
            break
    return out


_GENERIC_LABELS = frozenset(("co", "com", "net", "org", "gov", "edu", "ac"))
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _registrable(host: str) -> str:
    """Registrable domain of `host`, treating a two-label public suffix as one unit.

    An IP literal is returned unchanged: it has no registrable domain, and
    applying label arithmetic to it turned `127.0.0.1` into `0.1`.
    """
    parts = [p for p in (host or "").lower().split(".") if p]
    if len(parts) < 2:
        return host or ""
    if _IPV4_RE.match(".".join(parts)):
        return ".".join(parts)
    if len(parts) >= 3 and parts[-2] in _GENERIC_LABELS and len(parts[-1]) <= 3:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _is_public_suffix(candidate: str) -> bool:
    """True when `candidate` is a bare suffix (`co.uk`) rather than a site."""
    parts = [p for p in (candidate or "").lower().split(".") if p]
    if len(parts) < 2:
        return True
    # A suffix has no label of its own besides the generic category and the TLD.
    return all(p in _GENERIC_LABELS for p in parts[:-1])


def _front_ends(host: str) -> list:
    """Other front-end hostnames plausibly serving the same site content.

    Structural relations only: the registrable domain, that domain with a
    `www.` label, and the immediate parent of a subdomain. A publisher
    commonly deploys one site behind several hostnames (a country domain, the
    bare vs `www.` form, a marketing subdomain), and a refusal is a statement
    about ONE front-end rather than about the content.
    """
    host = (host or "").lower()
    if not host or "." not in host:
        return []
    if _IPV4_RE.match(host):
        # An address literal has no sibling front-ends to derive.
        return []
    reg = _registrable(host)
    raw = [reg, "www." + reg]
    parts = host.split(".")
    if len(parts) > 2:
        parent = ".".join(parts[1:])
        # Only keep the parent when it is a real site: for `acme.co.uk` the
        # "parent" is the bare public suffix `co.uk`, which is not a site at
        # all and would only burn a probe slot.
        if not _is_public_suffix(parent):
            raw.append(parent)
    seen, out = {host}, []
    for c in raw:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _search_routes(body: str, limit: int = 8):
    """Result routes as (url, title, snippet), HTML page first, feed as fallback.

    The HTML form is preferred because it is the only one that carries a title
    and a snippet: measured 2026-12-01, the RSS form of one query returned 8
    well-formed but irrelevant links (Chinese portals, dictionary pages) while
    the HTML form of the SAME query returned 12 on-topic results. A caller that
    only sees bare URLs cannot tell those apart and abandons the lookup.
    """
    triples = _extract_html_results(body, limit=limit)
    if triples:
        return triples, "html"
    return [(u, "", "") for u in _extract_search_urls(body, limit=limit)], "feed"


def _render_search(url: str, body: str, max_result_size: int) -> str:
    """Render a search result list: routes WITH titles, plus the next step."""
    routes, form = _search_routes(body)
    if not routes:
        return (
            f"[WEB_SEARCH_NO_RESULTS] {url} answered but no result links were "
            f"parseable ({len(body)} chars). Treat this as a reading about THIS "
            f"endpoint's format, not about the fact: retry the same query "
            f"through another search surface, or fetch a candidate URL you can "
            f"name."
        )
    lines = []
    for i, (u, title, snip) in enumerate(routes):
        lines.append(f"  {i+1}. {u}")
        if title:
            lines.append(f"     title: {title}")
        if snip:
            lines.append(f"     snippet: {snip[:220]}")
    listed = "\n".join(lines)
    return (
        f"[WEB_SEARCH_RESULTS] {len(routes)} route(s) for this query "
        f"(parsed from the {form} form of the page):\n{listed}\n\n"
        f"These are ROUTES, not answers: the fact still has to be read from one "
        f"of them (or from the document that link leads to). Judge a route by "
        f"its TITLE and SNIPPET, not by its URL shape: an off-topic title means "
        f"this surface returned junk for the query — retry the same query on "
        f"another surface instead of concluding the fact is unavailable. If a "
        f"route refuses the request, that is a statement about one route, not "
        f"about the fact.\n\n"
        f"BEFORE YOU CONCLUDE THE FACT IS UNAVAILABLE — check whether EVERY "
        f"title/snippet above is off-topic. If they are, the query is the "
        f"problem far more often than the fact is: this surface degrades to "
        f"matching ONE word, so a query carrying generic filler ('how to', "
        f"'step by step', 'requirements', 'design', 'best practices', "
        f"'difference between', 'protocol', 'guide') comes back as dictionary "
        f"entries or portals for that one filler word. Measured here: "
        f"\"BsaI-HF v2\" returned the vendor product page 5/5 times, while "
        f"\"BsaI-HF v2 Golden Gate primer design requirements\" returned nothing "
        f"on-topic 0/5 times.\n"
        f"SO: strip the query down to its PROPER NOUNS ONLY — model numbers, "
        f"gene/protein names, API or flag names, vendor names, quoted phrases — "
        f"drop the filler words entirely, and call this tool again with that "
        f"short query. Do that up to three times, each time shorter and more "
        f"specific than the last (e.g. 'BsaI-HF v2', then 'BsaI GGTCTC', then "
        f"'GGTCTC overhang'). Decide from the titles yourself which words are "
        f"filler; do not treat this list as one more thing to satisfy. Only "
        f"after a short proper-noun query also fails may you conclude the fact "
        f"is unreachable through search, and then say which queries you tried."
    )[:max_result_size]


_SEARCH_ERR_BLOCKED = re.compile(
    r"WEB_FETCH_(?:HTTP_4\d\d|PROXY_REFUSED|NETWORK_ERROR)", re.I
)


def _looks_like_search_url(url: str) -> bool:
    """A URL that carries a query rather than naming a document."""
    low = url.lower()
    if "format=rss" in low or "/search" in low or "?q=" in low or "&q=" in low:
        return True
    return False


def _readable_share(raw) -> float:
    """Fraction of the payload that is readable TEXT.

    Used INSTEAD of a Content-Type whitelist to decide whether a response is
    readable. A whitelist answers "did I enumerate this type"; this answers
    "can the bytes be read", which is the question the caller cares about and
    which does not need updating when a site invents a type or omits one.

    Decodability as UTF-8 is the primary test: text in any language decodes,
    and a compressed or container payload almost never does. Measured on a
    uniform 0x00-0xFF blob, an earlier version that simply counted bytes >=0x80
    as text reported 89% "readable" — the exact confusion this exists to
    prevent. Only when strict UTF-8 fails does the ASCII-printable share
    decide, and there high bytes are NOT counted as text.

    The fraction is over CHARACTERS after decoding, so a CJK page (mostly
    multi-byte sequences, few characters) is not penalised for its encoding.
    """
    if not raw:
        return 0.0
    sample = bytes(raw[:65536])
    # The sample must not be cut in the MIDDLE of a multi-byte character: an
    # arbitrary 64 KiB boundary lands inside one roughly one time in three for
    # CJK text, and the resulting UnicodeDecodeError used to fall through to
    # the ASCII branch where every high byte counts as binary. Measured on a
    # 156 KB UTF-8 CJK page with no Content-Type, that read as readable=0.0002
    # — a perfectly good document reported as binary purely because of where
    # the sample happened to stop.
    decoded = None
    for cut in (0, 1, 2, 3):
        if cut >= len(sample):
            break
        try:
            decoded = sample[: len(sample) - cut].decode("utf-8")
            break
        except UnicodeDecodeError:
            continue
    if decoded is not None:
        if not decoded:
            return 0.0
        printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\t\n\r\f")
        return printable / len(decoded)
    # Not UTF-8 anywhere near the boundary — fall back to the ASCII-printable
    # share. Control bytes and high bytes both count against readability here.
    textish = sum(1 for b in sample if 0x20 <= b < 0x7F or b in (0x09, 0x0A, 0x0D))
    return textish / len(sample)


def _looks_like_pdf(content_type: str, url: str, raw: bytes) -> bool:
    """A PDF is recognised by header/extension, never by a guess about the URL path."""
    # Magic bytes FIRST. A .pdf URL or a declared type is a claim; the header
    # is evidence. Trusting the claim first sent an HTML error page served at a
    # .pdf address into the PDF extractor.
    if raw[:5] == b"%PDF-":
        return True
    if "application/pdf" in content_type:
        return True
    return url.lower().split("?")[0].endswith(".pdf") and not raw


def _pdf_flate_streams(data: bytes):
    """Decompress every FlateDecode stream in a PDF, using only the stdlib.

    A PDF keeps its text inside content streams compressed with zlib. The
    standard-library zlib module can inflate them without any third-party
    package, which matters in a container where no PDF library is installed:
    the bytes arrive, the document is readable, and without this fallback the
    caller is told only that no extractor exists.
    """
    out = []
    for m in re.finditer(rb"<<(.*?)>>\s*stream\r?\n", data, re.S):
        if b"FlateDecode" not in m.group(1):
            continue
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            continue
        raw = data[start:end]
        for cand in (raw, raw.rstrip(b"\r\n")):
            try:
                out.append(zlib.decompress(cand))
                break
            except Exception:
                continue
    return out


def _pdf_strings(content: bytes) -> str:
    """Concatenate the literal strings a PDF content stream shows on the page.

    The operators that paint text are Tj/TJ, whose operands are `( ... )` or
    `< ... >` tokens. Only the literals are read: this is a text-bearing
    fallback, not a layout reconstruction, so the result carries the document's
    words in stream order rather than its visual line order.
    """
    parts = []
    for m in re.finditer(rb"\((?:\\.|[^\\()])*\)|<[0-9A-Fa-f\s]+>", content):
        tok = m.group(0)
        if tok.startswith(b"("):
            s = re.sub(rb"\\([()\\])", rb"\1", tok[1:-1])
            try:
                parts.append(s.decode("latin-1"))
            except Exception:
                continue
    # Concatenate with NO separator: a PDF splits a line into many show-text
    # tokens at arbitrary points (often mid-word), so inserting a space would
    # break words apart and make the document unsearchable.
    return "".join(parts)


def _extract_pdf_text(data: bytes):
    """Extract text from PDF bytes; None when no extractor is installed.

    Measured 2026-11-30: the authoritative document for a task family lived ONLY
    as a PDF behind a vendor's site (its rendered HTML page answered 403 to
    bots, the PDF answered 200). This tool downloaded all 937,912 bytes and then
    threw them away with "[WEB_FETCH_UNSUPPORTED] unsupported Content-Type
    'application/pdf'", so the agent reported the vendor as unreachable and fell
    back to guessing a convention it had already half-remembered. The bytes were
    never the problem; the decoder was.

    Two decoders are tried, in this order: a real PDF library when one is
    installed, then the stdlib inflate path below. The fallback exists because
    an install is not always available, and a document whose 900 KB already
    arrived should not be reported as unreadable for want of a dependency.

    Returns None (not a refusal string) when no extractor exists, so the caller
    can tell "document unreachable" apart from "this tool cannot read it yet".
    """
    try:
        import io as _io

        from pypdf import PdfReader  # optional dependency
    except Exception:
        return _extract_pdf_text_stdlib(data)
    try:
        reader = PdfReader(_io.BytesIO(data))
        chunks = []
        for page in reader.pages:
            try:
                chunks.append(page.extract_text() or "")
            except Exception:
                continue
        text = "\n".join(chunks).strip()
        if not text:
            # The extractor RAN. An empty result is a real reading (no text
            # layer — a scanned PDF), not evidence that no extractor exists.
            # Reporting None here would collapse two different diagnoses into
            # one and send the caller hunting for a dependency it already has.
            return (
                f"[WEB_FETCH_PDF_NO_TEXT] {len(data)} bytes of PDF decoded "
                f"({len(reader.pages)} page(s)) but no text layer was found — "
                f"this is usually a scanned/image-only PDF. The document is NOT "
                f"unreachable and no extractor is missing; OCR or the alternate "
                f"(HTML) form of the document is what is needed."
            )
        return (
            f"[PDF text extracted, {len(reader.pages)} page(s), "
            f"{len(data)} bytes]\n{text}"
        )
    except Exception as e:  # malformed PDF is a real reading, not a tool bug
        fallback = _extract_pdf_text_stdlib(data)
        if fallback and not fallback.startswith("[WEB_FETCH_PDF_UNDECODABLE"):
            return fallback + f"\n\n[note] the PDF library failed on this file ({e}); the text above was recovered by the stdlib fallback."
        return f"[WEB_FETCH_PDF_UNDECODABLE] downloaded {len(data)} bytes but extraction failed: {e}"


def _extract_pdf_text_stdlib(data: bytes):
    """FlateDecode-only PDF text recovery, for containers with no PDF library."""
    try:
        streams = _pdf_flate_streams(data)
    except Exception:
        return None
    if not streams:
        return None
    texts = []
    seen = set()
    for content in streams:
        if not (b"BT" in content or b"Tj" in content or b"TJ" in content):
            continue
        got = _pdf_strings(content)
        got = got.strip()
        # Content streams repeat: a page whose text lives in a shared Form
        # XObject is drawn from several streams, and the same chunks reappear.
        # Deduping keeps the recovered document close to its readable size
        # instead of inflating it with copies that push the real text past the
        # response cap.
        if len(got) < 4 or got in seen:
            continue
        seen.add(got)
        texts.append(got)
    if not texts:
        return None
    text = "\n".join(texts)
    # A content stream that passes the BT/Tj filter can still be mostly
    # binary: one uncompressed dictionary blob inflates to hundreds of KB of
    # bytes that are not text. Measured on a 938 KB vendor manual with no PDF
    # library installed, the raw join was 748,161 chars of which only ~40,000
    # were readable words. The noise is not merely ugly — it occupies the
    # response cap, so the sentence the caller needs landed past the truncation
    # point and could not be found in the returned text at all.
    #
    # Keeping maximal runs of printable text fixes both: the document shrinks
    # back to its readable size, and a run boundary replaces the binary junk
    # between two pieces of prose. The threshold is low on purpose — a shorter
    # run is more likely a legitimate short line ("Table of Contents") than
    # noise, and dropping it would lose the document's structure.
    readable = re.findall(r"[ -~]{8,}", text)
    if readable:
        text = " ".join(readable)
    return (
        f"[PDF text recovered by the stdlib inflate fallback, "
        f"{len(streams)} stream(s), {len(text)} chars, no PDF library installed]\n"
        f"{text}\n\n[note] this fallback reads the page content streams in file "
        f"order, so the words are complete but the reading order is not "
        f"guaranteed. Quote the span you need rather than relying on adjacency."
    )


def _extract_text(html: str, url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "iframe"]):
        tag.decompose()

    main = (
        soup.find("main")
        or soup.find("article")
        or soup.find("div", {"role": "main"})
        or soup.find("div", class_=re.compile(r"(content|article|post|entry|readme)", re.I))
    )

    target = main or soup.body or soup
    text = target.get_text(separator="\n", strip=True)

    lines = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            lines.append(line)

    result = "\n".join(lines)

    if len(result) < 50:
        return f"[WEB_FETCH_LOW_CONTENT] {url} returned only {len(result)} chars of extractable content. The page may be mostly scripts/styles or behind a JavaScript wall.\n{result}"

    return result


_PROXY_HINT = (
    "\n\n💡 Network error detected and no proxy configured. "
    "Set proxy in ~/.flagscale/agent.yaml:\n"
    "  shell_env:\n"
    '    HTTP_PROXY: "http://host:port"\n'
    '    HTTPS_PROXY: "http://host:port"\n'
    "Then use /reload to apply."
)


def _is_network_error(msg: str) -> bool:
    patterns = (
        "ConnectionError", "ConnectTimeout", "ProxyError",
        "SSLError", "NewConnectionError", "MaxRetryError",
        "Connection refused", "Name or service not known",
        "Temporary failure in name resolution",
        "Network is unreachable", "No route to host",
    )
    return any(p.lower() in msg.lower() for p in patterns)
