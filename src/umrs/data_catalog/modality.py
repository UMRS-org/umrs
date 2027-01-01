"""Modality detection from extension and magic bytes."""

from __future__ import annotations

from pathlib import PurePosixPath

_MAGIC = {
    b"\xff\xd8\xff": "image",
    b"\x89PNG\r\n\x1a\n": "image",
    b"GIF87a": "image",
    b"GIF89a": "image",
    b"BM": "image",
    b"II*\x00": "image",
    b"MM\x00*": "image",
    b"RIFF": "video",  # may be audio/webp; refined below
    b"FLV": "video",
    b"\x00\x00\x01\xba": "video",  # MPEG program stream pack start code
    b"FORM": "binary",  # AIFF/AIFF-C are refined below
    b".snd": "audio",
    b"fLaC": "audio",
    b"OggS": "audio",
    b"ID3": "audio",
}
_RIFF_MODALITIES = {b"WEBP": "image", b"WAVE": "audio"}
_FORM_MODALITIES = {b"AIFF": "audio", b"AIFC": "audio"}
_ISO_BMFF_AUDIO_BRANDS = {b"M4A ", b"M4B ", b"M4P "}
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
_EBML_DOCTYPE_ID = 0x4282
_EBML_VIDEO_DOCTYPES = {b"matroska", b"webm"}
_MP3_FRAME_SYNC_BYTES = {0xE2, 0xE3, 0xF2, 0xF3, 0xFA, 0xFB}
_TEXT_EXTENSIONS = {".txt", ".md", ".log", ".csv", ".tsv", ".json", ".yaml", ".yml"}
_STRUCTURED_EXTENSIONS = {".json", ".csv", ".tsv", ".yaml", ".yml"}
_DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".ppt"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".mpg", ".mpeg"}
_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
_NOTEBOOK_EXTENSIONS = {".ipynb"}
_DIRECT_SUFFIX_MODALITIES = {
    **dict.fromkeys(_DOC_EXTENSIONS, "document"),
    **dict.fromkeys(_IMAGE_EXTENSIONS, "image"),
    **dict.fromkeys(_VIDEO_EXTENSIONS, "video"),
    **dict.fromkeys(_AUDIO_EXTENSIONS, "audio"),
}
_CODE_EXTENSIONS = {
    ".py",
    ".pyw",
    ".pyx",
    ".pxd",  # Python
    ".cpp",
    ".cc",
    ".cxx",
    ".c++",
    ".hpp",
    ".hh",
    ".hxx",
    ".h",
    ".c",  # C/C++
    ".cu",
    ".cuh",  # CUDA
    ".rs",
    ".go",
    ".rb",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".kt",
    ".swift",  # Other
    ".sh",
    ".bash",
    ".zsh",  # Shell
    ".f90",
    ".f95",
    ".f03",
    ".f",
    ".for",  # Fortran
}


def _is_mp3_frame(head: bytes) -> bool:
    """Recognize a complete MPEG 1/2/2.5 Layer III frame header."""
    if len(head) < 4 or head[0] != 0xFF or head[1] not in _MP3_FRAME_SYNC_BYTES:
        return False
    return (head[2] & 0xF0) != 0xF0 and (head[2] & 0x0C) != 0x0C


def _is_adts_frame(head: bytes) -> bool:
    """Recognize an ADTS AAC fixed header."""
    if len(head) < 7 or head[0] != 0xFF or head[1] & 0xF6 != 0xF0:
        return False
    return (head[2] & 0x3C) >> 2 <= 12


def _is_audio_frame(head: bytes) -> bool:
    return _is_adts_frame(head) or _is_mp3_frame(head)


def _read_ebml_vint(
    data: bytes, offset: int, *, keep_marker: bool
) -> tuple[int, int] | None:
    """Read an EBML variable-length integer, returning its value and end offset."""
    if offset >= len(data):
        return None
    first = data[offset]
    width = 1
    marker = 0x80
    while width <= 8 and not first & marker:
        width += 1
        marker >>= 1
    if width > 8 or offset + width > len(data):
        return None
    value = first if keep_marker else first & (marker - 1)
    for byte in data[offset + 1 : offset + width]:
        value = (value << 8) | byte
    return value, offset + width


def _read_ebml_size(data: bytes, offset: int) -> tuple[int, int] | None:
    result = _read_ebml_vint(data, offset, keep_marker=False)
    if result is None:
        return None
    size, end = result
    width = end - offset
    if size == (1 << (7 * width)) - 1:
        return None  # Unknown sizes are not valid for an EBML header.
    return result


def _is_ebml_video(head: bytes) -> bool:
    """Require a complete EBML header containing a Matroska/WebM DocType."""
    if not head.startswith(_EBML_MAGIC):
        return False
    header_size = _read_ebml_size(head, len(_EBML_MAGIC))
    if header_size is None:
        return False
    size, offset = header_size
    header_end = offset + size
    if header_end > len(head):
        return False
    doctype = b""
    while offset < header_end:
        element_id = _read_ebml_vint(head, offset, keep_marker=True)
        if element_id is None:
            return False
        element_id, offset = element_id
        element_size = _read_ebml_size(head, offset)
        if element_size is None:
            return False
        size, offset = element_size
        element_end = offset + size
        if element_end > header_end:
            return False
        if element_id == _EBML_DOCTYPE_ID:
            doctype = head[offset:element_end]
        offset = element_end
    return doctype in _EBML_VIDEO_DOCTYPES


def _ogg_page_starts_with_theora(
    head: bytes, offset: int, body_offset: int, segment_count: int
) -> bool:
    return (
        (head[offset + 5] & 0x01) == 0
        and segment_count > 0
        and head[offset + 27] >= 7
        and head[body_offset : body_offset + 7] == b"\x80theora"
    )


def _is_ogg_theora(head: bytes) -> bool:
    """Check only the first packet of each Ogg beginning-of-stream page."""
    head = head[:4096]
    offset = 0
    while offset + 27 <= len(head):
        if head[offset : offset + 4] != b"OggS" or head[offset + 4] != 0:
            return False
        segment_count = head[offset + 26]
        body_offset = offset + 27 + segment_count
        if body_offset > len(head):
            return False
        if head[offset + 5] & 0x02 and _ogg_page_starts_with_theora(
            head, offset, body_offset, segment_count
        ):
            return True
        offset = body_offset + sum(head[offset + 27 : body_offset])
    return False


def _refine_magic_modality(magic: bytes, label: str, head: bytes) -> str:
    if magic == b"RIFF":
        return _RIFF_MODALITIES.get(head[8:12], "video")
    if magic == b"FORM":
        return _FORM_MODALITIES.get(head[8:12], "binary")
    if magic == b".snd" and len(head) < 24:
        return "binary"
    if magic == b"OggS" and _is_ogg_theora(head):
        return "video"
    return label


def _magic_modality(head: bytes) -> str | None:
    for magic, label in _MAGIC.items():
        if head.startswith(magic):
            return _refine_magic_modality(magic, label, head)
    if head.startswith((b"%PDF", b"PK\x03\x04")):
        return "document"
    if head.startswith(_EBML_MAGIC):
        return "video" if _is_ebml_video(head) else "binary"
    iso_bmff_modality = _iso_bmff_modality(head)
    if iso_bmff_modality is not None:
        return iso_bmff_modality
    if _is_audio_frame(head):
        return "audio"
    return None


def _iso_bmff_modality(head: bytes) -> str | None:
    if len(head) < 12 or head[4:8] != b"ftyp":
        return None
    if head[8:12] in _ISO_BMFF_AUDIO_BRANDS:
        return "audio"
    return "video"


def detect_modality(filename: str, content: bytes) -> str:
    """Return a coarse modality label for catalog metadata."""
    suffix = PurePosixPath(filename).suffix.lower()
    if suffix in _NOTEBOOK_EXTENSIONS:
        return "notebook"
    if suffix in _CODE_EXTENSIONS:
        return "code"
    if suffix in _TEXT_EXTENSIONS and suffix not in {".csv", ".tsv", ".json"}:
        return "text"
    if suffix in _STRUCTURED_EXTENSIONS:
        return "structured"
    direct_modality = _DIRECT_SUFFIX_MODALITIES.get(suffix)
    if direct_modality is not None:
        return direct_modality

    magic_modality = _magic_modality(content)
    if magic_modality is not None:
        return magic_modality
    try:
        content[:4096].decode("utf-8")
        return "text"
    except UnicodeDecodeError:
        pass
    return "binary"


def filename_signals(filename: str) -> list[str]:
    """Extract searchable tokens from a filename."""
    name = PurePosixPath(filename).name
    stem = PurePosixPath(name).stem
    parts = [p for p in stem.replace("-", "_").split("_") if p]
    return [name, *parts]


def is_document_filename(filename: str) -> bool:
    """True when the filename extension is a document type needing full-file parse."""
    return PurePosixPath(filename).suffix.lower() in _DOC_EXTENSIONS
