#!/usr/bin/env python3
"""/ingest-media entry point: download video, extract frames, parse transcript.

Prints a markdown report to stdout listing frame paths + transcript. Claude
then Reads each frame path to see the video.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path


SCRIPT_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(SCRIPT_DIR))

from download import download  # noqa: E402
from orchestrate import orchestrate, render_article  # noqa: E402
from frames import (  # noqa: E402
    MAX_FPS, auto_fps, auto_fps_focus, extract, extract_scene_change,
    format_time, get_metadata, parse_time, select_hero_frames,
)
from hook import analyse_hook  # noqa: E402
from pacing import compute_pacing  # noqa: E402
from report import write_report  # noqa: E402
from transcribe import filter_range, format_transcript, parse_vtt  # noqa: E402
from whisper import load_api_key, transcribe_video  # noqa: E402

MIN_FRAMES_PER_ITEM = 10


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="ingest-media",
        description="Download a video, extract auto-scaled frames, and surface the transcript.",
    )
    ap.add_argument("source", help="Video URL, article/post URL, or local file path")
    ap.add_argument(
        "--max-media",
        type=int,
        default=5,
        help="For article/post URLs: process at most N media items (default 5)",
    )
    ap.add_argument("--max-frames", type=int, default=80, help="Cap on frame count (default 80, hard max 100)")
    ap.add_argument("--resolution", type=int, default=512, help="Frame width in pixels (default 512)")
    ap.add_argument("--fps", type=float, default=None, help="Override auto-fps")
    ap.add_argument("--start", type=str, default=None, help="Range start (SS, MM:SS, or HH:MM:SS)")
    ap.add_argument("--end", type=str, default=None, help="Range end (SS, MM:SS, or HH:MM:SS)")
    ap.add_argument("--out-dir", type=str, default=None, help="Working directory (default: tmp)")
    ap.add_argument(
        "--no-whisper",
        action="store_true",
        help="Disable Whisper fallback. Report frames-only if no captions available.",
    )
    ap.add_argument(
        "--whisper",
        choices=["groq", "openai"],
        default=None,
        help="Force a specific Whisper backend. Default: prefer Groq, fall back to OpenAI.",
    )
    ap.add_argument(
        "--intent",
        type=str,
        default="",
        help="Why the user wants this media ingested. Shapes report.md TL;DR + entity emphasis.",
    )
    ap.add_argument(
        "--no-scene-change",
        action="store_true",
        help="Force uniform frame sampling (skip scene-change detection).",
    )
    ap.add_argument(
        "--no-hook-microscope",
        action="store_true",
        help="Skip the dense 0-10s hook re-pass.",
    )
    args = ap.parse_args()
    return run_ingest(args)


def process_item(args, work: Path, dl: dict, source: str, max_frames: int) -> Path:
    video_path = dl["video_path"]

    meta = get_metadata(video_path)
    full_duration = meta["duration_seconds"]

    start_sec = parse_time(args.start)
    end_sec = parse_time(args.end)

    if start_sec is not None and start_sec < 0:
        raise SystemExit("--start must be non-negative")
    if end_sec is not None and start_sec is not None and end_sec <= start_sec:
        raise SystemExit("--end must be greater than --start")
    if full_duration > 0 and start_sec is not None and start_sec >= full_duration:
        raise SystemExit(f"--start {start_sec:.1f}s is past end of video ({full_duration:.1f}s)")

    effective_start = start_sec if start_sec is not None else 0.0
    effective_end = end_sec if end_sec is not None else full_duration
    effective_duration = max(0.0, effective_end - effective_start)
    focused = start_sec is not None or end_sec is not None

    if focused:
        fps, target = auto_fps_focus(effective_duration, max_frames=max_frames)
    else:
        fps, target = auto_fps(effective_duration, max_frames=max_frames)
    if args.fps is not None:
        fps = min(args.fps, MAX_FPS)
        target = max(1, int(round(fps * effective_duration)))

    scope = (
        f"{format_time(effective_start)}-{format_time(effective_end)} ({effective_duration:.1f}s)"
        if focused else f"full {effective_duration:.1f}s"
    )
    print(f"[ingest-media] extracting ~{target} frames at {fps:.3f} fps over {scope}…", file=sys.stderr)

    use_scene = (not args.no_scene_change) and not focused and args.fps is None
    if use_scene:
        print("[ingest-media] extracting scene-change frames (one per shot)…", file=sys.stderr)
        frames = extract_scene_change(
            video_path,
            work / "frames",
            scene_threshold=0.3,
            resolution=args.resolution,
            max_frames=max_frames,
            uniform_fallback_min=10,
            start_seconds=start_sec,
            end_seconds=end_sec,
        )
        sampling_mode = (
            "scene-change" if frames and frames[0].get("source") == "scene-change"
            else "uniform-fallback"
        )
    else:
        frames = extract(
            video_path,
            work / "frames",
            fps=fps,
            resolution=args.resolution,
            max_frames=max_frames,
            start_seconds=start_sec,
            end_seconds=end_sec,
        )
        sampling_mode = "uniform"

    # Pacing: derive scene-change timestamps from frame metadata.
    if sampling_mode == "scene-change":
        scene_times = [f["timestamp_seconds"] for f in frames]
    else:
        scene_times = []
    pacing = compute_pacing(
        scene_times=scene_times,
        video_duration=effective_duration,
        motion_scores=None,
    )

    # Hook microscope: dense pass over [0, 10s] when not in focused mode.
    if (not args.no_hook_microscope) and (not focused) and full_duration >= 30.0:
        print("[ingest-media] running hook microscope on first 10s…", file=sys.stderr)
        hook_backend, hook_key = (None, None)
        if not args.no_whisper:
            hook_backend, hook_key = load_api_key(args.whisper)
        hook_result = analyse_hook(
            video_path, work,
            backend=hook_backend, api_key=hook_key,
            full_video_duration=full_duration,
        )
    else:
        hook_result = {"frames": [], "words": [], "segments": [], "ran": False,
                       "skipped_reason": "focused mode or short video or --no-hook-microscope"}

    transcript_segments: list[dict] = []
    transcript_text: str | None = None
    transcript_source: str | None = None
    if dl.get("subtitle_path"):
        try:
            all_segments = parse_vtt(dl["subtitle_path"])
            transcript_segments = filter_range(all_segments, start_sec, end_sec) if focused else all_segments
            transcript_text = format_transcript(transcript_segments)
            transcript_source = "captions"
        except Exception as exc:
            print(f"[ingest-media] subtitle parse failed: {exc}", file=sys.stderr)

    if not transcript_segments and not args.no_whisper:
        backend, api_key = load_api_key(args.whisper)
        if backend and api_key:
            try:
                all_segments, used_backend = transcribe_video(
                    video_path,
                    work / "audio.mp3",
                    backend=backend,
                    api_key=api_key,
                )
                transcript_segments = filter_range(all_segments, start_sec, end_sec) if focused else all_segments
                transcript_text = format_transcript(transcript_segments)
                transcript_source = f"whisper ({used_backend})"
            except SystemExit as exc:
                print(f"[ingest-media] whisper fallback failed: {exc}", file=sys.stderr)
        else:
            hint = (
                f"--whisper {args.whisper} was set but the matching API key is missing"
                if args.whisper else
                "no subtitles and no Whisper API key found"
            )
            setup_py = SCRIPT_DIR / "setup.py"
            print(
                f"[ingest-media] {hint} — run `python3 {setup_py}` to enable the Whisper fallback",
                file=sys.stderr,
            )

    info = dl.get("info") or {}

    # Build report.md (the ingest-ready artifact).
    hero_frames = select_hero_frames(frames, pacing=pacing)
    report_path = write_report(
        out_path=work / "report.md",
        source=source,
        title=info.get("title") or Path(source).stem,
        duration_seconds=full_duration,
        intent=args.intent,
        transcript_segments=transcript_segments,
        transcript_source=transcript_source,
        all_frames=frames,
        hero_frames=hero_frames,
        pacing=pacing,
        hook=hook_result,
    )

    print()
    print("# ingest-media: video report")
    print()
    print(f"- **Source:** {source}")
    if info.get("title"):
        print(f"- **Title:** {info['title']}")
    if info.get("uploader"):
        print(f"- **Uploader:** {info['uploader']}")
    print(f"- **Duration:** {format_time(full_duration)} ({full_duration:.1f}s)")
    if focused:
        print(
            f"- **Focus range:** {format_time(effective_start)} → {format_time(effective_end)} "
            f"({effective_duration:.1f}s)"
        )
    if meta.get("width") and meta.get("height"):
        print(f"- **Resolution:** {meta['width']}x{meta['height']} ({meta.get('codec') or 'unknown codec'})")
    mode = "focused" if focused else "full"
    print(f"- **Frames:** {len(frames)} @ {fps:.3f} fps, {mode} mode (budget {target}, max {max_frames})")
    print(f"- **Frame size:** {args.resolution}px wide")
    if transcript_segments:
        in_range = " in range" if focused else ""
        print(
            f"- **Transcript:** {len(transcript_segments)} segments{in_range} "
            f"(via {transcript_source or 'captions'})"
        )
    else:
        print("- **Transcript:** none available")

    if not focused and full_duration > 600:
        mins = int(full_duration // 60)
        print()
        print(
            f"> **Warning:** This is a {mins}-minute video. Frame coverage is sparse at this length — "
            "accuracy degrades noticeably on anything over 10 minutes. For better results, "
            "re-run with `--start HH:MM:SS --end HH:MM:SS` to zoom into a specific section."
        )

    print()
    print("## Frames")
    print()
    print(f"Frames live at: `{work / 'frames'}`")
    print()
    print(
        "**Read each frame path below with the Read tool to view the image.** "
        "Frames are in chronological order; `t=MM:SS` is the absolute timestamp in the source video."
    )
    print()
    for frame in frames:
        print(f"- `{frame['path']}` (t={format_time(frame['timestamp_seconds'])})")

    print()
    print("## Transcript")
    print()
    if transcript_text:
        label = transcript_source or "captions"
        if focused:
            print(f"_Source: {label}. Filtered to {format_time(effective_start)} → {format_time(effective_end)}:_")
        else:
            print(f"_Source: {label}._")
        print()
        print("```")
        print(transcript_text)
        print("```")
    elif focused and dl.get("subtitle_path"):
        print(f"_No transcript lines fell inside {format_time(effective_start)} → {format_time(effective_end)}._")
    else:
        setup_py = SCRIPT_DIR / "setup.py"
        print(
            "_No transcript available — proceed with frames only. "
            "Captions were missing and the Whisper fallback was unavailable "
            "(no API key set, or `--no-whisper` was used). "
            f"Run `python3 {setup_py}` to enable Whisper, then re-run._"
        )

    print()
    print("---")
    print(f"_Report (ingest-ready): `{report_path}`_")
    print(f"_Work dir: `{work}` — delete when done._")
    return report_path


def split_frame_budget(max_frames: int, items: int) -> int:
    """Per-item frame cap so a page with N videos costs about one video's worth."""
    if items <= 1:
        return max_frames
    return max(MIN_FRAMES_PER_ITEM, max_frames // items)


def run_ingest(args) -> int:
    max_frames = min(args.max_frames, 100)

    if args.out_dir:
        work = Path(args.out_dir).expanduser().resolve()
    else:
        work = Path(tempfile.mkdtemp(prefix="ingest-media-"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"[ingest-media] working dir: {work}", file=sys.stderr)

    plan = orchestrate(args.source)
    jobs = plan["jobs"]

    if plan["kind"] != "page":
        dl = download(jobs[0]["source"], work / "download")
        process_item(args, work, dl, jobs[0]["source"], max_frames)
        return 0

    selected = jobs[: max(0, args.max_media)]
    per_item = split_frame_budget(max_frames, len(selected))
    status = {j["id"]: f"skipped (over --max-media {args.max_media})" for j in jobs[len(selected):]}
    article_path = work / "article.md"

    print()
    print("# ingest-media: page")
    print()
    print(f"- **Page:** {plan['page_url']}")
    if plan.get("title"):
        print(f"- **Title:** {plan['title']}")
    print(f"- **Article:** `{article_path}` (text with `[media-NN]` markers where each item appears)")
    print(f"- **Media found:** {len(jobs)}; processing {len(selected)} at up to {per_item} frames each")
    for job in jobs:
        print(f"  - `{job['id']}` {job['extractor']} ({job['origin']}): {job['source']}")

    for job in selected:
        item_dir = work / job["id"]
        print(f"[ingest-media] acquire {job['id']} via {job['extractor']}: {job['source']}", file=sys.stderr)
        try:
            dl = download(job["source"], item_dir / "download")
        except SystemExit as exc:
            status[job["id"]] = f"download failed: {exc}"
            print(f"[ingest-media] {job['id']} skipped: {exc}", file=sys.stderr)
            continue
        print()
        print(f"# ingest-media: {job['id']} (of {len(jobs)})")
        report_path = process_item(args, item_dir, dl, job["source"], per_item)
        status[job["id"]] = f"report → `{report_path.relative_to(work)}`"

    article_path.write_text(render_article(plan, status), encoding="utf-8")

    print()
    print("---")
    print("# ingest-media: page summary")
    print()
    for job in jobs:
        print(f"- `{job['id']}`: {status.get(job['id'], 'not attempted')}")
    print()
    print(
        f"_Read `{article_path}` for the post text. Each `[media-NN]` marker shows where that "
        "item sits in the article; tie frames and transcripts back to the surrounding text._"
    )
    print(f"_Work dir: `{work}` — delete when done._")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
