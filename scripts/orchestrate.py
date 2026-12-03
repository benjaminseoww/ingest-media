#!/usr/bin/env python3
"""Turn one source into a plan: zero or more media jobs plus optional article text.

A YouTube watch URL is one job. A blog post can be many: the post's own
upload (if any) plus every embedded player yt-dlp can handle, each tied to
where it appeared in the article.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urljoin, urlparse
from urllib.request import Request, urlopen

from download import VIDEO_EXTS, is_url

# Extractor families whose URLs are posts that carry their own text and may or
# may not carry media (yt-dlp matches every Substack /p/ URL, every tweet, ...).
TEXT_POST_FAMILIES = frozenset({
    "substack",
    "twitter",
    "tumblr",
    "reddit",
    "patreon",
    "instagram",
    "facebook",
    "imgur",
    "kickstarter",
    "blogger.com",
})

MIN_ARTICLE_CHARS = 200
PROBE_TIMEOUT = 120

_DETECT_SNIPPET = (
    "import sys\n"
    "from yt_dlp.extractor import gen_extractor_classes\n"
    "ies = [ie for ie in gen_extractor_classes() if ie.IE_NAME != 'generic']\n"
    "for url in sys.argv[1:]:\n"
    "    print(next((ie.IE_NAME for ie in ies if ie.suitable(url)), ''))\n"
)

_YOUTUBE_ID = re.compile(
    r"(?:youtube(?:-nocookie)?\.com/(?:embed|shorts|live|v)/|youtu\.be/)([A-Za-z0-9_-]{11})",
    re.I,
)
_VIMEO_ID = re.compile(r"vimeo\.com/(?:video/)?(\d+)", re.I)
_STATUS_ID = re.compile(r"(?:twitter|x)\.com/[^/]+/status/(\d+)", re.I)


def _ytdlp_python() -> str | None:
    """Interpreter that can import yt_dlp (Homebrew installs it in its own venv)."""
    exe = shutil.which("yt-dlp")
    if exe is None:
        return None
    try:
        first = Path(exe).resolve().read_text(encoding="utf-8").splitlines()[0]
    except Exception:
        return None
    if first.startswith("#!"):
        return first[2:].strip().split()[0]
    return None


def detect_extractors(urls: list[str]) -> list[str | None]:
    """Site-specific yt-dlp extractor name per URL, or None.

    Uses extractor.suitable() (a local regex match, no network) and skips the
    catch-all 'generic' extractor, which matches every URL.
    """
    if not urls:
        return []
    try:
        from yt_dlp.extractor import gen_extractor_classes

        ies = [ie for ie in gen_extractor_classes() if ie.IE_NAME != "generic"]
        return [next((ie.IE_NAME for ie in ies if ie.suitable(u)), None) for u in urls]
    except ImportError:
        pass

    py = _ytdlp_python()
    if py is None:
        raise SystemExit("yt-dlp is not installed. Install with: brew install yt-dlp")
    res = subprocess.run([py, "-c", _DETECT_SNIPPET, *urls], capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"yt-dlp extractor detection failed: {res.stderr.strip()}")
    lines = res.stdout.splitlines()
    return [(lines[i].strip() or None) if i < len(lines) else None for i in range(len(urls))]


def detect_extractor(url: str) -> str | None:
    return detect_extractors([url])[0]


def probe(url: str) -> dict | None:
    """Ask yt-dlp what a URL holds, without downloading. None if it can't extract."""
    if shutil.which("yt-dlp") is None:
        raise SystemExit("yt-dlp is not installed. Install with: brew install yt-dlp")
    cmd = [
        "yt-dlp", "-J",
        "--flat-playlist", "--no-playlist",
        "--ignore-no-formats-error",
        "--no-warnings",
        "--", url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT)
    except subprocess.TimeoutExpired:
        print(f"[ingest-media] probe timed out: {url}", file=sys.stderr)
        return None
    if res.returncode != 0 or not res.stdout.strip():
        err = res.stderr.strip().splitlines()
        print(f"[ingest-media] probe found nothing: {err[-1] if err else url}", file=sys.stderr)
        return None
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return None


def has_media(info: dict | None) -> bool:
    if not info:
        return False
    if info.get("_type") == "playlist":
        return bool(info.get("entries"))
    return bool(info.get("formats") or info.get("url"))


def canonicalize_media_url(raw: str, base: str | None = None) -> str | None:
    url = raw.strip()
    if not url or url.startswith(("javascript:", "data:", "mailto:", "#")):
        return None
    if url.startswith("//"):
        url = "https:" + url
    elif base and not is_url(url):
        url = urljoin(base, url)
    if not is_url(url):
        return None

    parsed = urlparse(url)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")

    yt = _YOUTUBE_ID.search(url)
    if yt:
        return f"https://www.youtube.com/watch?v={yt.group(1)}"
    if host in ("youtube.com", "youtube-nocookie.com"):
        vid = parse_qs(parsed.query).get("v", [None])[0]
        if vid and len(vid) == 11:
            return f"https://www.youtube.com/watch?v={vid}"

    vm = _VIMEO_ID.search(url)
    if vm:
        return f"https://vimeo.com/{vm.group(1)}"

    st = _STATUS_ID.search(url)
    if st:
        return f"https://x.com/i/status/{st.group(1)}"

    if Path(parsed.path).suffix.lower() in VIDEO_EXTS:
        return parsed._replace(fragment="").geturl()
    return parsed._replace(fragment="", query="").geturl()


_SKIP_ALWAYS = {"script", "style", "noscript", "template", "svg", "nav", "aside", "form", "button"}
_SKIP_OUTSIDE_MAIN = {"header", "footer"}
_MAIN_TAGS = {"article", "main"}
_BLOCK_TAGS = {"p", "div", "section", "li", "blockquote", "pre", "figcaption", "td",
               "h1", "h2", "h3", "h4", "h5", "h6", "br", "hr"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_CONTAINERS = {"body", "div", "section", "article", "main", "td"}
_SENTENCE_CHARS = 40
AUDIO_EXTS = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".oga", ".opus", ".flac"}


def _embed_from_attrs(raw: str) -> str | None:
    try:
        attrs = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(attrs, dict):
        return None
    vid = attrs.get("videoId") or attrs.get("video_id")
    if isinstance(vid, str) and len(vid) == 11:
        return f"https://www.youtube.com/watch?v={vid}"
    url = attrs.get("url") or attrs.get("src")
    if isinstance(url, str) and (
        _STATUS_ID.search(url) or _VIMEO_ID.search(url) or _YOUTUBE_ID.search(url)
        or "instagram.com/" in url or "tiktok.com/" in url
    ):
        return url
    return None


class ArticleParser(HTMLParser):
    """Collect readable blocks and embedded players in document order.

    blocks: list of {"kind": "text"|"heading"|"media", "text"|"url", "main", "path"}
    where path is the ids of the containers (div, section, ...) the block sits in.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[dict] = []
        self.meta: dict[str, str] = {}
        self.title: str | None = None
        self._skip_tag: str | None = None
        self._skip_depth = 0
        self._main = 0
        self._quote = 0
        self._video = 0
        self._in_title = False
        self._buf: list[str] = []
        self._heading: int | None = None
        self._stack: list[tuple[str, int]] = []
        self._next_id = 0

    def _block(self, **fields) -> None:
        fields["main"] = self._main > 0
        fields["path"] = tuple(cid for _, cid in self._stack)
        self.blocks.append(fields)

    def _flush(self) -> None:
        text = " ".join(" ".join(self._buf).split())
        self._buf = []
        if not text:
            return
        if self._heading:
            self._block(kind="heading", level=self._heading, text=text)
        else:
            self._block(kind="text", text=text)

    def _media(self, url: str | None) -> None:
        if url:
            self._flush()
            self._block(kind="media", url=url)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        ad = {k.lower(): v for k, v in attrs if v}
        if tag == "meta":
            key = (ad.get("property") or ad.get("name") or "").lower()
            if key and ad.get("content"):
                self.meta.setdefault(key, ad["content"])
            return
        if tag == "title":
            self._in_title = True
            return
        if self._skip_tag:
            if tag == self._skip_tag:
                self._skip_depth += 1
            return
        if tag in _SKIP_ALWAYS or (tag in _SKIP_OUTSIDE_MAIN and not self._main):
            self._flush()
            self._skip_tag, self._skip_depth = tag, 1
            return
        if tag in _MAIN_TAGS:
            self._flush()
            self._main += 1
        if tag in _CONTAINERS:
            self._flush()
            self._next_id += 1
            self._stack.append((tag, self._next_id))
        if tag in _BLOCK_TAGS:
            self._flush()
            self._heading = _HEADINGS.get(tag)
        if tag == "blockquote":
            self._quote += 1
        if tag in ("iframe", "embed"):
            self._media(ad.get("src") or ad.get("data-src"))
        elif tag == "video":
            self._video += 1
            self._media(ad.get("src") or ad.get("data-src"))
        elif tag == "source" and self._video:
            self._media(ad.get("src"))
        elif ad.get("data-attrs"):
            # Substack renders YouTube/tweet/Vimeo embeds as divs carrying JSON.
            self._media(_embed_from_attrs(ad["data-attrs"]))
        elif tag == "a" and self._quote:
            # Tweet / Instagram embeds are a blockquote with a link to the post.
            href = ad.get("href") or ""
            if _STATUS_ID.search(href) or "instagram.com/" in href or "tiktok.com/" in href:
                self._media(href)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            return
        if self._skip_tag:
            if tag == self._skip_tag:
                self._skip_depth -= 1
                if not self._skip_depth:
                    self._skip_tag = None
            return
        if tag in _BLOCK_TAGS:
            self._flush()
            self._heading = None
        if tag == "blockquote" and self._quote:
            self._quote -= 1
        if tag == "video" and self._video:
            self._video -= 1
        if tag in _MAIN_TAGS and self._main:
            self._flush()
            self._main -= 1
        if tag in _CONTAINERS and any(t == tag for t, _ in self._stack):
            self._flush()
            while self._stack and self._stack.pop()[0] != tag:
                pass

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title = (self.title or "") + data
            return
        if not self._skip_tag:
            self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()


def _text_chars(blocks: list[dict]) -> int:
    return sum(len(b["text"]) for b in blocks if b["kind"] != "media")


def _content_blocks(blocks: list[dict]) -> list[dict]:
    """Keep the article body: <article>/<main> if present, else the densest container."""
    main = [b for b in blocks if b["main"]]
    if _text_chars(main) >= MIN_ARTICLE_CHARS:
        return main

    # Readability-style: sentence-length paragraphs vote for their parent and
    # (at half weight) grandparent container; the top-scoring container wins.
    score: dict[int, float] = {}
    for b in blocks:
        if b["kind"] != "text" or len(b["text"]) < _SENTENCE_CHARS or not b["path"]:
            continue
        score[b["path"][-1]] = score.get(b["path"][-1], 0) + len(b["text"])
        if len(b["path"]) > 1:
            score[b["path"][-2]] = score.get(b["path"][-2], 0) + len(b["text"]) / 2
    if not score:
        return blocks
    best = max(score, key=score.get)
    picked = [b for b in blocks if best in b["path"]]
    return picked if _text_chars(picked) >= MIN_ARTICLE_CHARS else blocks


def parse_article(html: str, page_url: str) -> dict:
    """Readable text blocks + embedded media URLs, in document order."""
    parser = ArticleParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception as exc:
        print(f"[ingest-media] HTML parse stopped early: {exc}", file=sys.stderr)

    blocks = _content_blocks(parser.blocks)

    og_video = parser.meta.get("og:video:secure_url") or parser.meta.get("og:video:url") \
        or parser.meta.get("og:video")
    if og_video:
        blocks.insert(0, {"kind": "media", "url": og_video, "main": True})

    seen: set[str] = set()
    out: list[dict] = []
    for b in blocks:
        if b["kind"] != "media":
            out.append(b)
            continue
        url = canonicalize_media_url(b["url"], page_url)
        if not url or url in seen or url.rstrip("/") == page_url.rstrip("/"):
            continue
        seen.add(url)
        out.append({"kind": "media", "url": url})

    title = parser.meta.get("og:title") or parser.meta.get("twitter:title") \
        or " ".join((parser.title or "").split()) or None
    return {"title": title, "blocks": out}


_SUBSTACK_PRELOADS = re.compile(
    r'<script[^>]*\bid="preloads-json"[^>]*>(.*?)</script>', re.S | re.I
)


def substack_post(html: str, page_url: str) -> dict | None:
    """Post body and native upload from a Substack page (incl. custom domains).

    yt-dlp's Substack extractor reads an older window._preloads format and
    fails on current pages; the same data now lives in a JSON script tag.
    """
    m = _SUBSTACK_PRELOADS.search(html)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
        if isinstance(data, str):
            data = json.loads(data)
    except json.JSONDecodeError:
        return None
    post = data.get("post") if isinstance(data, dict) else None
    if not isinstance(post, dict):
        return None

    origin = "{0.scheme}://{0.netloc}".format(urlparse(post.get("canonical_url") or page_url))
    media: list[str] = []
    upload = (post.get("videoUpload") or {}).get("id")
    if post.get("type") == "video" and upload:
        media.append(f"{origin}/api/v1/video/upload/{upload}/src?type=mp4")
    return {
        "title": post.get("title"),
        "body_html": post.get("body_html") or "",
        "media": media,
        "podcast_url": post.get("podcast_url") if post.get("type") == "podcast" else None,
    }


def fetch_page(url: str) -> tuple[str, str] | None:
    req = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with urlopen(req, timeout=30) as resp:
            ctype = resp.headers.get_content_type()
            if ctype not in ("text/html", "application/xhtml+xml"):
                print(f"[ingest-media] page is {ctype}, not HTML: {url}", file=sys.stderr)
                return None
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.geturl(), resp.read().decode(charset, errors="replace")
    except (URLError, TimeoutError, ValueError) as exc:
        print(f"[ingest-media] page fetch failed: {exc}", file=sys.stderr)
        return None


def _job(source: str, extractor: str | None, origin: str) -> dict:
    return {"id": "", "source": source, "extractor": extractor, "origin": origin}


def _number(jobs: list[dict]) -> list[dict]:
    for i, job in enumerate(jobs, start=1):
        job["id"] = f"media-{i:02d}"
    return jobs


def plan_page(url: str, extractor: str | None) -> dict:
    fetched = fetch_page(url)
    page_url = fetched[0] if fetched else url
    substack = substack_post(fetched[1], page_url) if fetched else None

    if substack:
        article = parse_article(f"<article>{substack['body_html']}</article>", page_url)
        article["title"] = substack["title"] or article["title"]
        native = None
    else:
        article = parse_article(fetched[1], page_url) if fetched else {"title": None, "blocks": []}
        native = probe(url)

    if not fetched and native is None:
        raise SystemExit(f"Could not fetch {url} as a page or as media.")

    jobs: list[dict] = []
    seen: set[str] = {page_url.rstrip("/"), url.rstrip("/")}

    for src in (substack or {}).get("media", []):
        jobs.append(_job(src, "substack-upload", "native"))
        seen.add(src.rstrip("/"))

    if has_media(native) and native.get("_type") != "playlist":
        src = native.get("webpage_url") or url
        jobs.append(_job(src, native.get("extractor") or extractor, "native"))
        seen.add(src.rstrip("/"))

    embed_urls = [b["url"] for b in article["blocks"] if b["kind"] == "media"]
    for embed, ie in zip(embed_urls, detect_extractors(embed_urls)):
        direct = Path(urlparse(embed).path).suffix.lower() in VIDEO_EXTS
        if (ie or direct) and embed.rstrip("/") not in seen:
            seen.add(embed.rstrip("/"))
            jobs.append(_job(embed, ie or "direct", "embed"))

    # yt-dlp's generic extractor knows embed patterns we don't scan for.
    if native and native.get("_type") == "playlist":
        extra: list[str] = []
        for entry in native.get("entries") or []:
            src = entry.get("url") or entry.get("webpage_url")
            if not src:
                continue
            canon = canonicalize_media_url(src) or src
            if Path(urlparse(canon).path).suffix.lower() in AUDIO_EXTS:
                continue
            if canon.rstrip("/") not in seen:
                seen.add(canon.rstrip("/"))
                extra.append(canon)
        for src, ie in zip(extra, detect_extractors(extra)):
            jobs.append(_job(src, ie or "generic", "yt-dlp-embed"))

    text_chars = sum(len(b.get("text", "")) for b in article["blocks"])
    post_text = None
    if native and text_chars < MIN_ARTICLE_CHARS:
        post_text = native.get("description") or None

    return {
        "kind": "page",
        "source": url,
        "page_url": page_url,
        "extractor": extractor,
        "title": article["title"] or (native or {}).get("title"),
        "blocks": article["blocks"],
        "post_text": post_text,
        "podcast_url": (substack or {}).get("podcast_url"),
        "jobs": _number(jobs),
    }


def orchestrate(source: str) -> dict:
    """Classify a source and return its plan. Does not download anything."""
    if not is_url(source):
        return {"kind": "local", "source": source, "jobs": _number([_job(source, None, "local")])}

    extractor = detect_extractor(source)
    family = (extractor or "").split(":")[0].lower()
    if extractor and family not in TEXT_POST_FAMILIES:
        print(f"[ingest-media] orchestrate: single media via {extractor}", file=sys.stderr)
        return {"kind": "media", "source": source,
                "jobs": _number([_job(source, extractor, "native")])}

    print(f"[ingest-media] orchestrate: reading as a page (extractor={extractor or 'none'})", file=sys.stderr)
    plan = plan_page(source, extractor)
    print(f"[ingest-media] orchestrate: {len(plan['jobs'])} media item(s) found", file=sys.stderr)
    return plan


def render_article(plan: dict, status: dict[str, str]) -> str:
    """article.md: page text with each media item marked where it appeared."""
    jobs = plan["jobs"]
    by_url = {j["source"].rstrip("/"): j for j in jobs}
    placed: set[str] = set()

    def marker(job: dict) -> str:
        placed.add(job["id"])
        state = status.get(job["id"], "not attempted")
        return f"> **[{job['id']}]** {job['extractor']} · {job['source']} · {state}"

    title = plan.get("title") or plan["page_url"]
    lines = [
        "---",
        f"source: {plan['page_url']}",
        f"title: {title}",
        f"extractor: {plan.get('extractor') or 'none'}",
        f"media_items: {len(jobs)}",
        "---",
        "",
        f"# {title}",
        "",
    ]
    for job in jobs:
        if job["origin"] == "native":
            lines += [marker(job), ""]

    for b in plan["blocks"]:
        if b["kind"] == "heading":
            lines += ["#" * min(b["level"] + 1, 6) + " " + b["text"], ""]
        elif b["kind"] == "text":
            lines += [b["text"], ""]
        else:
            job = by_url.get(b["url"].rstrip("/"))
            if job and job["id"] not in placed:
                lines += [marker(job), ""]

    if plan.get("post_text"):
        lines += ["## Post text", "", plan["post_text"], ""]
    if plan.get("podcast_url"):
        lines += [f"> Podcast audio (not processed, frames need video): {plan['podcast_url']}", ""]

    rest = [j for j in jobs if j["id"] not in placed]
    if rest:
        lines += ["## Other media on this page", ""]
        for job in rest:
            lines += [marker(job), ""]
    if not any(b["kind"] != "media" for b in plan["blocks"]) and not plan.get("post_text"):
        lines += ["_No article text extracted._", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: orchestrate.py <url-or-path>", file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps(orchestrate(sys.argv[1]), indent=2))
