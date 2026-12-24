"""The Security Watch redactor's address patterns: same result, linear time."""

from __future__ import annotations

import ipaddress
import random
import re
import time

import pytest
from umrs.security_watch import redaction
from umrs.security_watch.redaction import redact_model_summary

#: The pattern before 2026-12-25, kept here only as the reference to compare
#: with. It is polynomial on long runs of ``:``; never run it on a long input.
_OLD_IPV6_RE = re.compile(
    r"(?<![\w.])(?:\[[0-9A-Fa-f:.]*:[0-9A-Fa-f:.]*\]|"
    r"[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:]*)(?![\w.])"
)

ADDRESSES = (
    "::1",
    "::",
    "2001:db8::1",
    "2001:0db8:0000:0000:0000:ff00:0042:8329",
    "fe80::1ff:fe23:4567:890a",
    "::ffff:192.0.2.7",
    "2001:db8::192.0.2.7",
    "[2001:db8::1]",
    "[::1]",
    "[::ffff:192.0.2.7]",
    "[192.0.2.7]",
)
NOT_ADDRESSES = (
    "12:30:45",
    "ab:cd",
    "dead:beef",
    "a:b:c:d:e:f:1:2:3",
    "12345::1",
    "::g",
    "[]",
    "[abc]",
    "[:]",
    "cafe",
    "00:1a:2b:3c:4d:5e",
    ":",
    ":::",
    "1::2::3",
)
#: Half-bracketed text: the address inside is redacted, the bracket stays.
HALF_BRACKETED = ("[::1", "::1]", "[2001:db8::1", "[[::1]]")
FRAMES = (
    "{}",
    "from {} today",
    "host={} port=22",
    "{}:8443",
    "{}x",
    "x{}",
    "{}.",
    ".{}",
    "({})",
    "{},{}",
    "{}:zzz",
    "http://{}/path",
    "[{}]:443",
    "{}%eth0",
    "a{}b {}",
    "{}:1z",
    "{}::z",
    "[{}]x",
    "[{}].",
    "[[{}]]_",
    "{}:{}:z",
)


def _old_redact(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        try:
            ipaddress.ip_address(match.group(0).strip("[]"))
        except ValueError:
            return match.group(0)
        return redaction.REDACTED_IP

    return _OLD_IPV6_RE.sub(replace, redaction._IPV4_RE.sub(replace, text))


def _new_redact(text: str) -> str:
    clean = redaction._IPV4_RE.sub(redaction._replace_ip, text)
    return redaction._IPV6_RE.sub(redaction._replace_ipv6, clean)


@pytest.mark.parametrize("frame", FRAMES)
def test_every_address_form_redacts_as_before(frame: str) -> None:
    for value in ADDRESSES + NOT_ADDRESSES + HALF_BRACKETED:
        text = frame.replace("{}", value)
        assert _new_redact(text) == _old_redact(text), text


@pytest.mark.parametrize("seed", range(8))
def test_random_address_like_text_redacts_as_before(seed: int) -> None:
    rng = random.Random(seed)
    alphabet = "01af:::..[]z_ "
    for _ in range(5000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14)))
        assert _new_redact(text) == _old_redact(text), repr(text)


@pytest.mark.parametrize("value", ADDRESSES)
def test_an_address_is_redacted(value: str) -> None:
    clean = redact_model_summary(f"seen from {value} today")
    assert "<ip>" in clean
    assert "192.0.2.7" not in clean and "db8" not in clean and "::1" not in clean
    assert not re.search(r"[0-9a-f]{2,}:[0-9a-f]{2,}:", clean)


@pytest.mark.parametrize("value", NOT_ADDRESSES)
def test_what_is_not_an_address_is_kept(value: str) -> None:
    assert redact_model_summary(f"seen {value} today") == f"seen {value} today"


@pytest.mark.parametrize(
    "unit",
    ["0:", ":", "0", "f", "[:", "[", "::", "0:0", "[0:", ":0", "a:b::", "1.", ".:"],
)
@pytest.mark.parametrize("tail", ["", "z", "]", ".", " ::1"])
def test_a_long_run_without_a_valid_end_is_scrubbed_in_linear_time(unit: str, tail: str) -> None:
    text = unit * (100_000 // len(unit)) + tail
    started = time.perf_counter()
    clean = _new_redact(text)
    elapsed = time.perf_counter() - started
    assert elapsed < 1.0, f"{elapsed:.2f}s"
    assert clean.endswith(" <ip>") if tail == " ::1" else clean == text or "<ip>" in clean


def test_the_uncapped_public_scrubber_is_fast_on_the_inputs_the_scanner_named() -> None:
    for text in ("[:" + ":" * 100_000, "0" * 100_000, ":" * 100_000, "::" + ":" * 100_000):
        started = time.perf_counter()
        redaction._redact_untrusted(text)
        assert time.perf_counter() - started < 1.0
