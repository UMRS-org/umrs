"""Content-Disposition filenames for object downloads (RFC 6266/5987)."""

from __future__ import annotations

import io

import pytest
from umrs.api._ranged_download import DownloadAsk, ObjectMeta, content_disposition, stream_object


class _S3:
    def head_object(self, **_kwargs):
        return {"ContentLength": 4, "ContentType": "text/csv", "ETag": '"etag"'}

    def get_object(self, **_kwargs):
        return {"Body": io.BytesIO(b"data")}


def _meta(key: str, content_type: str = "text/csv") -> ObjectMeta:
    return ObjectMeta(
        key=key,
        size=4,
        etag='"etag"',
        last_modified="",
        content_type=content_type,
    )


@pytest.mark.parametrize(
    ("range_header", "status"),
    [(None, 200), ("bytes=0-1", 206)],
)
def test_non_ascii_download_has_ascii_fallback_and_utf8_filename(range_header, status):
    response = stream_object(
        _S3(),
        "bucket",
        "results/結果.csv",
        DownloadAsk(range_header=range_header),
    )

    assert response.status_code == status
    assert response.headers["Content-Disposition"] == (
        'attachment; filename="??.csv"; '
        "filename*=UTF-8''%E7%B5%90%E6%9E%9C.csv"
    )
    assert response.headers["Content-Disposition"].isascii()


def test_plain_ascii_filename_keeps_the_existing_header():
    assert content_disposition(_meta("results/report.csv"), None) == (
        'attachment; filename="report.csv"'
    )


@pytest.mark.parametrize(
    ("character", "encoded"),
    [('"', "%22"), ("\\", "%5C"), ("\r", "%0D"), ("\n", "%0A")],
)
def test_filename_characters_cannot_inject_headers_or_path_parts(character, encoded):
    response = stream_object(
        _S3(),
        "bucket",
        f"results/結果{character}X-Injected: yes.csv",
        DownloadAsk(),
    )
    value = response.headers["Content-Disposition"]

    assert "\r" not in value
    assert "\n" not in value
    assert "results/" not in value
    assert encoded in value
    assert not any(name.lower() == b"x-injected" for name, _ in response.raw_headers)


def test_inline_is_still_limited_to_the_existing_allowlist():
    assert content_disposition(_meta("結果.csv"), "inline").startswith("inline;")
    assert content_disposition(
        _meta("結果.csv", "application/octet-stream"), "inline"
    ).startswith("attachment;")
    assert content_disposition(_meta("結果.csv"), None).startswith("attachment;")
