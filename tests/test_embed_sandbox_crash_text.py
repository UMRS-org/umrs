"""A sandbox that dies before it answers must name its cause."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from umrs.knowledge import embed_sandbox


def _failure(stderr: str) -> str:
    done = SimpleNamespace(stdout="", stderr=stderr, returncode=2)
    with pytest.raises(embed_sandbox.EmbeddingSandboxError) as failure:
        embed_sandbox._reply_object(done, "umrs.knowledge.embed_worker")
    return str(failure.value)


def test_a_go_crash_keeps_its_first_line():
    registers = "\n".join(f"r{i}     0x{i:x}" for i in range(200))
    text = _failure("runtime/cgo: pthread_create failed\nSIGABRT: abort\n" + registers)
    assert "pthread_create failed" in text and len(text) < 800


def test_a_traceback_keeps_its_last_line():
    assert "ValueError: bad" in _failure("line\n" * 400 + "ValueError: bad")


def test_a_short_text_is_whole():
    assert _failure("no such image").endswith("stderr=no such image")
