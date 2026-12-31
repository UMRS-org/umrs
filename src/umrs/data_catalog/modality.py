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
    b"fLaC": "audio",
    b"OggS": "audio",
    b"ID3": "audio",
}
_RIFF_MODALITIES = {b"WEBP": "image", b"WAVE": "audio"}
_ISO_BMFF_AUDIO_BRANDS = {b"M4A ", b"M4B ", b"M4P "}
_MP3_FRAME_SYNC_BYTES = {0xE2, 0xE3, 0xF2, 0xF3, 0xFA, 0xFB}
_TEXT_EXTENSIONS = {".txt", ".md", ".log", ".csv", ".tsv", ".json", ".yaml", ".yml"}
_STRUCTURED_EXTENSIONS = {".json", ".csv", ".tsv", ".yaml", ".yml"}
_DOC_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".pptx", ".ppt"}
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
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


def _magic_modality(head: bytes) -> str | None:
    for magic, label in _MAGIC.items():
        if head.startswith(magic):
            if magic == b"RIFF":
                return _RIFF_MODALITIES.get(head[8:12], "video")
            return label
    if head.startswith((b"%PDF", b"PK\x03\x04")):
        return "document"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        if head[8:12] in _ISO_BMFF_AUDIO_BRANDS:
            return "audio"
        return "video"
    if _is_audio_frame(head):
        return "audio"
    return None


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

    magic_modality = _magic_modality(content[:16])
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
