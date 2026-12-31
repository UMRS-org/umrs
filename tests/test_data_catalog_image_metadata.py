"""Tests for searchable image metadata."""

import io

from umrs.data_catalog.extract import extract_content


def test_png_textual_metadata_is_searchable():
    from PIL import Image, PngImagePlugin

    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Description", "A lighthouse beside the catalog sea")
    metadata.add_itxt("parameters", "Steps: 20, Sampler: Euler")
    for index in range(30):
        value = "x" * 10_000 if index == 0 else f"value-{index}"
        metadata.add_text(f"field-{index}", value)

    output = io.BytesIO()
    image = Image.new("P", (8, 6), 0)
    image.save(
        output,
        format="PNG",
        pnginfo=metadata,
        icc_profile=b"\x00\x01binary-profile",
        transparency=b"\x00\x01",
    )

    _, text, tags = extract_content("metadata.png", output.getvalue())

    assert (tags, text.startswith("format=PNG; size=(8, 6)"), len(text) <= 4_000) == (
        [],
        True,
        True,
    )
    assert all(
        (
            "png:Description=A lighthouse beside the catalog sea" in text,
            "png:parameters=Steps: 20, Sampler: Euler" in text,
            "icc_profile" not in text,
            "binary-profile" not in text,
            "transparency" not in text,
        )
    )
    assert (
        text.count("png:"),
        "png:field-17=value-17" in text,
        "png:field-18=" not in text,
        "x" * 201 not in text,
    ) == (20, True, True, True)
