"""Cutting a recording into clips, and where that may run (ADR-083 amendment
2027-01-02). CI takes ffmpeg from the image the servers ship."""

from __future__ import annotations

import base64
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from umrs.knowledge import docmodels_client, docmodels_server, media_clips
from umrs.knowledge.ingest_worker import handle

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
TONE = ("-f", "lavfi", "-i")


def _made(tmp_path, name: str, *args: str) -> bytes:
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args, str(path)], check=True)
    return path.read_bytes()


def _tone(tmp_path, seconds: int) -> bytes:
    return _made(tmp_path, "t.wav", *TONE, f"sine=duration={seconds}")


def _streams(path) -> list[str]:
    probe = ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width"]
    done = subprocess.run([*probe, "-of", "csv=p=0", str(path)], capture_output=True, check=True)
    return done.stdout.decode().split()


@pytest.mark.parametrize(
    ("duration", "seconds"), [(5, 30), (1800, 30), (3600, 60), (3601, 61), (999999, 300)]
)
def test_longer_recordings_get_longer_clips(duration, seconds):
    assert media_clips.clip_seconds(duration) == seconds


@needs_ffmpeg
def test_a_sound_recording_is_cut_at_the_clip_length(tmp_path):
    made = media_clips.cut(_tone(tmp_path, 70), "audio")
    assert [(c.t_start, c.t_end) for c in made.clips] == [(0, 30), (30, 60), (60, 70)]
    assert {c.mime for c in made.clips} == {"audio/mpeg"} and made.covered == made.duration


@needs_ffmpeg
def test_a_video_is_cut_small_and_silent(tmp_path):
    picture = "testsrc=size=1281x721:duration=45:rate=10"
    sources = (*TONE, picture, *TONE, "sine=duration=45")
    video = _made(tmp_path, "v.mp4", *sources, "-pix_fmt", "yuv444p", "-shortest")
    made = media_clips.cut(video, "video")
    assert [(c.t_start, round(c.t_end)) for c in made.clips] == [(0, 30), (30, 45)]
    for index, clip in enumerate(made.clips):
        path = tmp_path / f"c{index}.mp4"
        path.write_bytes(clip.content)
        assert _streams(path) == ["video,640"]


@needs_ffmpeg
def test_past_the_last_clip_the_rest_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(media_clips, "MAX_CLIPS", 2)
    monkeypatch.setattr(media_clips, "MAX_CLIP_SECONDS", 30)
    made = media_clips.cut(_tone(tmp_path, 100), "audio")
    assert (len(made.clips), made.covered, round(made.duration)) == (2, 60.0, 100)


@needs_ffmpeg
@pytest.mark.parametrize("kind", ["noise", "concat", "hls"])
def test_a_playlist_or_noise_is_refused_for_good(tmp_path, kind):
    """A playlist names other files: it must not be opened, even a valid one."""
    target = tmp_path / "secret.ts"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", *TONE, "sine=duration=2", str(target)], check=True
    )
    content = {
        "noise": "not a recording",
        "concat": f"ffconcat version 1.0\nfile '{target}'\n",
        "hls": f"#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n{target}\n#EXT-X-ENDLIST\n",
    }[kind]
    with pytest.raises(media_clips.ClipError) as failure:
        media_clips.cut(content.encode(), "audio")
    assert failure.value.permanent


@needs_ffmpeg
def test_a_sound_file_has_no_video(tmp_path):
    with pytest.raises(media_clips.ClipError, match="no video stream") as failure:
        media_clips.cut(_tone(tmp_path, 2), "video")
    assert failure.value.permanent


def test_an_oversized_recording_is_refused_before_ffmpeg(monkeypatch):
    monkeypatch.setattr(media_clips, "MAX_SOURCE_BYTES", 3)
    with pytest.raises(media_clips.ClipError, match="over 3 bytes"):
        media_clips.cut(b"1234", "audio")


def test_ffmpeg_never_sees_the_service_token(monkeypatch):
    monkeypatch.setenv("UMRS_DOCMODELS_TOKEN", "secret")
    assert b"secret" not in media_clips._run(["env"], 10.0)


def test_a_queued_cut_ends_before_the_service_calls_it_stuck():
    """Overrunning the budget restarts the service every front shares."""
    work = media_clips.PROBE_TIMEOUT_S + media_clips.CUT_TIMEOUT_S
    waited = docmodels_server.DEFAULT_QUEUE_WAIT_S
    assert work + waited <= media_clips.SERVICE_BUDGET_S <= docmodels_server.DEFAULT_MAX_RUN_S


# ── the isolated lanes ──────────────────────────────────────────────────────

CLIP = media_clips.Clip(0.0, 2.0, "audio/mpeg", b"mp3")


@pytest.fixture
def fake_cut(monkeypatch):
    monkeypatch.setattr(media_clips, "cut", lambda *_a: media_clips.Clips(2.0, (CLIP,)))


def _service() -> TestClient:
    state = docmodels_server.ModelState(docling_dir="", gliner_dir="", loading=False)
    app = docmodels_server.create_app(state=state, warm=False, watch=False, token="tok")
    return TestClient(app)


def test_the_service_cuts_without_any_model_and_wants_its_token(fake_cut):
    body = media_clips.request_body(b"x", "audio")
    assert _service().post("/clips", json=body).status_code == 401
    reply = _service().post("/clips", json=body, headers={"Authorization": "Bearer tok"})
    assert media_clips.from_reply(reply.json()).clips == (CLIP,)


def test_the_sandbox_worker_speaks_the_same_reply(fake_cut):
    reply = handle({"op": "clips", **media_clips.request_body(b"x", "audio")})
    assert base64.b64decode(reply["clips"][0]["data_b64"]) == b"mp3"


def test_nothing_is_cut_in_the_server_process(monkeypatch):
    monkeypatch.setenv("UMRS_KNOWLEDGE_DOCMODELS_URL", "off")
    monkeypatch.delenv("UMRS_EMBEDDING_SANDBOX", raising=False)
    monkeypatch.setattr(media_clips, "cut", lambda *_a: pytest.fail("cut in the server"))
    with pytest.raises(media_clips.ClipError, match="no isolated lane") as failure:
        media_clips.cut_isolated(b"x", "audio")
    assert not failure.value.permanent


def test_a_refusal_is_final_and_an_outage_is_not(monkeypatch):
    monkeypatch.setenv("UMRS_KNOWLEDGE_DOCMODELS_URL", "http://docmodels:1")
    monkeypatch.setattr(docmodels_client, "clips", lambda *_a: {"refused": "no audio stream"})
    with pytest.raises(media_clips.ClipError, match="no audio stream") as refused:
        media_clips.cut_isolated(b"x", "audio")

    def down(*_args):
        raise docmodels_client.DocmodelsUnavailable("connect_failed")

    monkeypatch.setattr(docmodels_client, "clips", down)
    with pytest.raises(media_clips.ClipError, match="connect_failed") as outage:
        media_clips.cut_isolated(b"x", "audio")
    assert (refused.value.permanent, outage.value.permanent) == (True, False)


def test_a_recording_the_service_finds_too_large_is_not_tried_again(monkeypatch):
    def refuse(*_args):
        raise docmodels_client.DocmodelsUnavailable("too_large")

    monkeypatch.setenv("UMRS_KNOWLEDGE_DOCMODELS_URL", "http://docmodels:1")
    monkeypatch.setattr(docmodels_client, "clips", refuse)
    with pytest.raises(media_clips.ClipError) as failure:
        media_clips.cut_isolated(b"x", "audio")
    assert failure.value.permanent
