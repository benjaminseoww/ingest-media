"""Tests for source classification, article parsing, and article rendering."""
import sys
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

import orchestrate as orch  # noqa: E402
from watch import split_frame_budget  # noqa: E402

PAGE = "https://example.com/blog/post"

BODY = " ".join(["This paragraph is long enough to count as real article text."] * 5)

HTML = f"""
<html><head>
  <title>Fallback title</title>
  <meta property="og:title" content="A long essay">
  <meta property="og:video" content="https://www.youtube.com/embed/AAAAAAAAAAA">
</head>
<body>
  <nav><a href="/">Home</a> <iframe src="https://www.youtube.com/embed/NAVNAVNAVNA"></iframe></nav>
  <article>
    <header><h1>A long essay</h1></header>
    <p>{BODY}</p>
    <iframe src="https://www.youtube.com/embed/BBBBBBBBBBB?start=10"></iframe>
    <p>Between the clips.</p>
    <iframe src="https://player.vimeo.com/video/123456"></iframe>
    <blockquote class="twitter-tweet"><p>tweet text</p>
      <a href="https://twitter.com/foo/status/9876543210?ref=x">date</a></blockquote>
    <p>A link in prose is not an embed: <a href="https://youtu.be/CCCCCCCCCCC">watch</a></p>
    <video><source src="/media/clip.mp4" type="video/mp4"></video>
  </article>
  <aside><iframe src="https://www.youtube.com/embed/SIDESIDESID"></iframe></aside>
  <footer>Copyright</footer>
</body></html>
"""


class TestCanonicalize(unittest.TestCase):
    def test_youtube_variants(self):
        for raw in (
            "https://www.youtube.com/embed/dQw4w9WgXcQ?rel=0",
            "https://youtu.be/dQw4w9WgXcQ",
            "https://www.youtube-nocookie.com/embed/dQw4w9WgXcQ",
            "//www.youtube.com/watch?v=dQw4w9WgXcQ&t=5",
        ):
            self.assertEqual(
                orch.canonicalize_media_url(raw), "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            )

    def test_relative_direct_file_keeps_path(self):
        self.assertEqual(
            orch.canonicalize_media_url("/media/clip.mp4", PAGE),
            "https://example.com/media/clip.mp4",
        )

    def test_rejects_non_urls(self):
        self.assertIsNone(orch.canonicalize_media_url("javascript:void(0)"))
        self.assertIsNone(orch.canonicalize_media_url("#top"))


class TestParseArticle(unittest.TestCase):
    def setUp(self):
        self.parsed = orch.parse_article(HTML, PAGE)
        self.media = [b["url"] for b in self.parsed["blocks"] if b["kind"] == "media"]

    def test_title_prefers_og(self):
        self.assertEqual(self.parsed["title"], "A long essay")

    def test_embeds_in_document_order(self):
        self.assertEqual(self.media, [
            "https://www.youtube.com/watch?v=AAAAAAAAAAA",
            "https://www.youtube.com/watch?v=BBBBBBBBBBB",
            "https://vimeo.com/123456",
            "https://x.com/i/status/9876543210",
            "https://example.com/media/clip.mp4",
        ])

    def test_ignores_nav_aside_and_prose_links(self):
        joined = " ".join(self.media)
        self.assertNotIn("NAVNAVNAVNA", joined)
        self.assertNotIn("SIDESIDESID", joined)
        self.assertNotIn("CCCCCCCCCCC", joined)

    def test_keeps_article_header_drops_footer(self):
        headings = [b["text"] for b in self.parsed["blocks"] if b["kind"] == "heading"]
        self.assertEqual(headings, ["A long essay"])
        text = " ".join(b.get("text", "") for b in self.parsed["blocks"])
        self.assertIn("Between the clips.", text)
        self.assertNotIn("Copyright", text)
        self.assertNotIn("Home", text)


class TestDensityFallback(unittest.TestCase):
    def test_picks_densest_container_without_article_tag(self):
        html = f"""<body>
          <div id="side"><div>2024</div><div>2025</div><div>Archive links and tags</div></div>
          <div id="content"><h2>Real title</h2><p>{BODY}</p>
            <iframe src="https://www.youtube.com/embed/BBBBBBBBBBB"></iframe><p>{BODY}</p></div>
          <div id="sidebar-embed"><iframe src="https://www.youtube.com/embed/SIDESIDESID"></iframe></div>
        </body>"""
        parsed = orch.parse_article(html, PAGE)
        texts = [b.get("text") for b in parsed["blocks"] if b["kind"] != "media"]
        media = [b["url"] for b in parsed["blocks"] if b["kind"] == "media"]
        self.assertEqual(texts[0], "Real title")
        self.assertNotIn("2024", texts)
        self.assertEqual(media, ["https://www.youtube.com/watch?v=BBBBBBBBBBB"])


class TestSubstack(unittest.TestCase):
    def test_reads_preloads_json(self):
        post = {
            "post": {
                "type": "video",
                "title": "My vlog",
                "canonical_url": "https://pub.substack.com/p/my-vlog",
                "videoUpload": {"id": "abc-123"},
                "body_html": (
                    "<p>Intro text.</p>"
                    "<div class=\"youtube-wrap\" data-attrs='{\"videoId\":\"dQw4w9WgXcQ\"}'></div>"
                ),
            }
        }
        html = f'<script type="application/json" id="preloads-json">{orch.json.dumps(post)}</script>'
        got = orch.substack_post(html, "https://custom.example.com/p/my-vlog")
        self.assertEqual(got["media"], ["https://pub.substack.com/api/v1/video/upload/abc-123/src?type=mp4"])
        self.assertEqual(got["title"], "My vlog")

        parsed = orch.parse_article(f"<article>{got['body_html']}</article>", PAGE)
        self.assertEqual(
            [b["url"] for b in parsed["blocks"] if b["kind"] == "media"],
            ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
        )

    def test_not_substack(self):
        self.assertIsNone(orch.substack_post("<html></html>", PAGE))


class TestPlanAndRender(unittest.TestCase):
    def _plan(self, native=None):
        def fake_detect(urls):
            return [None if u.endswith(".mp4") else "embedded" for u in urls]

        with mock.patch.object(orch, "fetch_page", return_value=(PAGE, HTML)), \
             mock.patch.object(orch, "probe", return_value=native), \
             mock.patch.object(orch, "detect_extractors", side_effect=fake_detect):
            return orch.plan_page(PAGE, None)

    def test_page_without_native_media(self):
        plan = self._plan()
        self.assertEqual([j["id"] for j in plan["jobs"]],
                         ["media-01", "media-02", "media-03", "media-04", "media-05"])
        self.assertEqual(plan["jobs"][-1]["extractor"], "direct")
        self.assertTrue(all(j["origin"] == "embed" for j in plan["jobs"]))

    def test_native_media_goes_first(self):
        native = {"_type": "video", "formats": [{}], "webpage_url": PAGE + "/native",
                  "extractor": "Substack"}
        plan = self._plan(native)
        self.assertEqual(plan["jobs"][0]["origin"], "native")
        self.assertEqual(plan["jobs"][0]["source"], PAGE + "/native")

    def test_generic_playlist_extras_skip_audio(self):
        native = {"_type": "playlist", "entries": [
            {"url": "https://cdn.example.com/talk.mp3"},
            {"url": "https://players.example.net/v/42"},
        ]}
        plan = self._plan(native)
        extras = [j for j in plan["jobs"] if j["origin"] == "yt-dlp-embed"]
        self.assertEqual([j["source"] for j in extras], ["https://players.example.net/v/42"])

    def test_text_only_post_has_no_jobs(self):
        native = {"_type": "video", "formats": [], "description": "post body"}
        with mock.patch.object(orch, "fetch_page", return_value=None), \
             mock.patch.object(orch, "probe", return_value=native):
            plan = orch.plan_page("https://x.com/a/status/1", "twitter")
        self.assertEqual(plan["jobs"], [])
        self.assertEqual(plan["post_text"], "post body")

    def test_render_places_markers_inline(self):
        plan = self._plan()
        md = orch.render_article(plan, {"media-02": "report → `media-02/report.md`"})
        self.assertLess(md.index(BODY[:40]), md.index("[media-02]"))
        self.assertLess(md.index("[media-02]"), md.index("Between the clips."))
        self.assertIn("media-02/report.md", md)
        self.assertIn("[media-05]** direct", md)


class TestOrchestrateRouting(unittest.TestCase):
    def test_local_file(self):
        plan = orch.orchestrate("/tmp/clip.mp4")
        self.assertEqual(plan["kind"], "local")
        self.assertEqual(len(plan["jobs"]), 1)

    def test_dedicated_media_site_skips_page_fetch(self):
        with mock.patch.object(orch, "detect_extractor", return_value="youtube"), \
             mock.patch.object(orch, "plan_page") as page:
            plan = orch.orchestrate("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        page.assert_not_called()
        self.assertEqual(plan["kind"], "media")

    def test_text_post_site_is_read_as_page(self):
        with mock.patch.object(orch, "detect_extractor", return_value="Substack"), \
             mock.patch.object(orch, "plan_page", return_value={"kind": "page", "jobs": []}) as page:
            orch.orchestrate("https://foo.substack.com/p/bar")
        page.assert_called_once()


class TestFrameBudget(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_frame_budget(80, 1), 80)
        self.assertEqual(split_frame_budget(80, 4), 20)
        self.assertEqual(split_frame_budget(80, 20), 10)


if __name__ == "__main__":
    unittest.main()
