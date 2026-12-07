"""Hermetic validation for the curated portable UMRS Agent Skills."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import unittest
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_SKILLS_ROOT = _PACKAGE_ROOT / "src" / "umrs_mcp" / "skills"
_MANIFEST = _PACKAGE_ROOT / "src" / "umrs_mcp" / "contracts" / "agent-tools.json"
_REQUIRED_SKILLS = frozenset({"umrs", "umrs-workflows", "umrs-hpc", "umrs-knowledge"})
_SAFE_OPERATIONS = frozenset(
    {
        "agent_brief",
        "model_list",
        "model_details",
        "endpoint_list",
        "endpoint_status",
        "workflow_list",
        "workflow_describe",
        "workflow_plan",
        "workflow_status",
        "workflow_results",
        "job_list",
        "job_status",
        "job_events",
        "rag_query",
        "rag_list_documents",
    }
)
_ELEVATED_OPERATIONS = frozenset({"workflow_run", "workflow_cancel", "job_cancel", "job_retry"})
_UNSUPPORTED_TOOLS = frozenset(
    {
        "health",
        "hpc_script",
        "platform_guide",
        "rag_upload",
        "workflow_commit",
    }
)
_NOT_TOOLS = frozenset({"job_id", "workflow_id", "workflow_name", "model_type"})
_EXTRA_TOOL_FAMILIES = frozenset({"agent", "hpc", "knowledge", "platform"})
_FRONTMATTER = re.compile(r"\A---\n(?P<yaml>.*?)\n---\n(?P<body>.*)\Z", re.S)
_INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
_SNAKE_CASE = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+\Z")
_UNSUPPORTED_LABEL = re.compile(
    r"\bunsupported\b|\bnot exposed\b|\bnot callable\b|\bnot available\b"
    r"|\bnot in the current manifest\b",
    re.I,
)
_LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z")
_FORBIDDEN_CONTENT = (
    ("client-specific marker", re.compile(r"(?i)(?<![a-z0-9])r4(?:\b|_|\.)")),
    (
        "client slash command",
        re.compile(r"(?i)(?<![\w])/(?:workflow|workflows|job|jobs|rag|health)(?:\s|`|$)"),
    ),
    ("client-only site syntax", re.compile(r"(?i)\bsite\s*=\s*\S+")),
    ("client notification surface", re.compile(r"(?i)\bTUI\b|\bplatform_notifications\b")),
    ("unexpanded contract placeholder", re.compile(r"(?i){{\s*contract\b")),
    ("static site fact", re.compile(r"(?i)\b(?:ai4s|bdrt|data0|fugaku|rccs|rikyu|octopus)\b")),
    ("workstation path", re.compile(r"(?<![\w])/(?:home|Users)/")),
    ("private key material", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
    ("credential-bearing URL", re.compile(r"(?i)[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/:@]+@")),
    (
        "credential assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|password|secret|access[_-]?token|auth[_-]?token)"
            r"\s*[:=]\s*[\"']?[a-z0-9_./+=-]{8,}"
        ),
    ),
    (
        "presigned URL disclosure",
        re.compile(r"(?i)[?&](?:x-amz-signature|signature)=[0-9a-f]{12,}"),
    ),
    ("bearer token material", re.compile(r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{8,}\.")),
    ("API token material", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
)


def _manifest_operations() -> dict:
    data = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    return {entry["operation_id"]: entry for entry in data["operations"]}


def _json_scalar(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("invalid quoted or flow scalar") from exc


def _single_quoted_scalar(raw: str) -> str:
    if len(raw) < 2 or not raw.endswith("'"):
        raise ValueError("invalid single-quoted scalar")
    return raw[1:-1].replace("''", "'")


def _parse_scalar(raw: str):
    if raw.startswith(('"', "[", "{")):
        return _json_scalar(raw)
    if raw.startswith("'"):
        return _single_quoted_scalar(raw)
    if raw.lower() in {"null", "~"}:
        return None
    if raw.lower() in {"true", "false"}:
        return raw.lower() == "true"
    if _NUMBER.fullmatch(raw):
        return json.loads(raw)
    return raw


def _yaml_line(line: str):
    if not line.strip() or line.lstrip().startswith("#"):
        return None
    prefix = line[: len(line) - len(line.lstrip())]
    if "\t" in prefix or len(prefix) not in {0, 2}:
        raise ValueError("frontmatter supports only zero or two-space indentation")
    content = line.strip()
    if ":" not in content:
        raise ValueError("frontmatter line is not a key-value pair")
    key, raw = (part.strip() for part in content.split(":", 1))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError("invalid frontmatter key")
    return len(prefix), key, raw


def _add_nested_entry(data: dict, section: str | None, key: str, raw: str) -> None:
    if section is None or not raw or key in data[section]:
        raise ValueError("invalid nested frontmatter entry")
    data[section][key] = _parse_scalar(raw)


def _add_frontmatter_entry(data: dict, section: str | None, parsed: tuple):
    indent, key, raw = parsed
    if indent:
        _add_nested_entry(data, section, key, raw)
        return section
    if key in data:
        raise ValueError(f"duplicate frontmatter key: {key}")
    data[key] = _parse_scalar(raw) if raw else {}
    return key if not raw else None


def _parse_frontmatter(text: str) -> tuple[dict, str]:
    match = _FRONTMATTER.fullmatch(text)
    if not match:
        raise ValueError("SKILL.md needs delimited YAML frontmatter and a body")
    data = {}
    section = None
    for line in match.group("yaml").splitlines():
        parsed = _yaml_line(line)
        if parsed is None:
            continue
        section = _add_frontmatter_entry(data, section, parsed)
    return data, match.group("body")


def _name_description_errors(data: dict, skill_dir: Path) -> list[str]:
    errors = []
    name = data.get("name")
    description = data.get("description")
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name):
        errors.append(f"{skill_dir}: name must be lowercase alphanumeric with single hyphens")
    elif len(name) > 64 or name != skill_dir.name:
        errors.append(f"{skill_dir}: name must be at most 64 characters and match its directory")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        errors.append(
            f"{skill_dir}: description must be a non-empty string of at most 1024 characters"
        )
    return errors


def _metadata_errors(data: dict) -> list[str]:
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        return ["metadata must be a mapping"]
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()):
        return ["metadata keys and values must all be strings"]
    return []


def _frontmatter_errors(skill_dir: Path) -> list[str]:
    path = skill_dir / "SKILL.md"
    try:
        data, body = _parse_frontmatter(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{path}: {exc}"]
    errors = _name_description_errors(data, skill_dir)
    unknown = set(data) - {"name", "description", "license", "metadata"}
    if unknown:
        errors.append(f"{path}: unsupported frontmatter fields: {sorted(unknown)}")
    if data.get("license") != "Apache-2.0":
        errors.append(f"{path}: license must be Apache-2.0")
    errors.extend(f"{path}: {error}" for error in _metadata_errors(data))
    if not body.strip():
        errors.append(f"{path}: Markdown body must not be empty")
    if len(path.read_text(encoding="utf-8").splitlines()) >= 500:
        errors.append(f"{path}: SKILL.md must be under 500 lines")
    return errors


def _resource_errors(skill_dir: Path) -> list[str]:
    errors = []
    for path in skill_dir.rglob("*"):
        if not path.is_file() or path == skill_dir / "SKILL.md":
            continue
        relative = path.relative_to(skill_dir)
        one_level_reference = len(relative.parts) == 2 and relative.parts[0] == "references"
        if not one_level_reference or path.suffix != ".md":
            errors.append(f"{path}: only SKILL.md and one-level Markdown references are allowed")
    return errors


def _layout_errors(root: Path) -> list[str]:
    actual = {path.name for path in root.iterdir() if path.is_dir()}
    errors = []
    if actual != _REQUIRED_SKILLS:
        errors.append(
            f"missing or unexpected skill directories: {sorted(actual ^ _REQUIRED_SKILLS)}"
        )
    for name in sorted(actual & _REQUIRED_SKILLS):
        errors.extend(_resource_errors(root / name))
    return errors


def _link_errors(path: Path, text: str) -> list[str]:
    errors = []
    for match in _LINK.finditer(text):
        target = match.group(1).strip().split("#", 1)[0]
        if not target:
            continue
        if target.startswith("/") or re.match(r"[a-z][a-z0-9+.-]*:", target, re.I):
            errors.append(f"{path}: link must be relative: {target}")
            continue
        if ".." in Path(target).parts or not (path.parent / target).is_file():
            errors.append(f"{path}: missing or escaping relative link: {target}")
    return errors


def _tool_candidate(token: str, families: set[str]) -> bool:
    if token == "--allow-elevated" or token in _NOT_TOOLS:
        return False
    if token in _UNSUPPORTED_TOOLS:
        return True
    return bool(_SNAKE_CASE.fullmatch(token) and token.split("_", 1)[0] in families)


def _tool_errors(path: Path, text: str, operations: dict) -> list[str]:
    families = {name.split("_", 1)[0] for name in operations} | _EXTRA_TOOL_FAMILIES
    errors = []
    for paragraph in re.split(r"\n\s*\n", text):
        labelled_unsupported = bool(_UNSUPPORTED_LABEL.search(paragraph))
        for span in _INLINE_CODE.findall(paragraph):
            token = span.strip()
            if not _tool_candidate(token, families):
                continue
            if token in _UNSUPPORTED_TOOLS and labelled_unsupported:
                continue
            if token in _UNSUPPORTED_TOOLS:
                errors.append(f"{path}: `{token}` must be explicitly marked unsupported")
            elif token not in operations:
                errors.append(f"{path}: unknown MCP operation `{token}`")
    return errors


def _markdown_errors(path: Path, operations: dict) -> list[str]:
    text = path.read_text(encoding="utf-8")
    errors = _link_errors(path, text) + _tool_errors(path, text, operations)
    for label, pattern in _FORBIDDEN_CONTENT:
        if pattern.search(text):
            errors.append(f"{path}: forbidden {label}")
    return errors


def _validate_tree(root: Path) -> list[str]:
    errors = _layout_errors(root)
    operations = _manifest_operations()
    for name in sorted(_REQUIRED_SKILLS):
        skill_dir = root / name
        if skill_dir.is_dir():
            errors.extend(_frontmatter_errors(skill_dir))
    for path in root.rglob("*.md"):
        errors.extend(_markdown_errors(path, operations))
    return errors


def _copy_skills(destination: str) -> Path:
    copied = Path(destination) / "skills"
    shutil.copytree(_SKILLS_ROOT, copied)
    return copied


def _append_to_skill(root: Path, skill: str, text: str) -> None:
    path = root / skill / "SKILL.md"
    path.write_text(path.read_text(encoding="utf-8") + text, encoding="utf-8")


class SkillValidationTests(unittest.TestCase):
    def _assert_error(self, root: Path, fragment: str) -> None:
        errors = _validate_tree(root)
        self.assertTrue(any(fragment in error for error in errors), errors)

    def test_required_layout_and_manifest_inventory(self) -> None:
        actual = {path.name for path in _SKILLS_ROOT.iterdir() if path.is_dir()}
        self.assertEqual(actual, _REQUIRED_SKILLS)
        operations = _manifest_operations()
        self.assertTrue((_SAFE_OPERATIONS | _ELEVATED_OPERATIONS).issubset(operations))
        self.assertEqual(operations["workflow_commit"]["scope"], "companion-only")

    def test_curated_tree_is_valid(self) -> None:
        self.assertEqual(_validate_tree(_SKILLS_ROOT), [])

    def test_safe_and_elevated_operations_are_documented(self) -> None:
        baseline = (_SKILLS_ROOT / "umrs" / "SKILL.md").read_text(encoding="utf-8")
        for operation in sorted(_SAFE_OPERATIONS | _ELEVATED_OPERATIONS):
            with self.subTest(operation=operation):
                self.assertIn(f"`{operation}`", baseline)
        self.assertIn("--allow-elevated", baseline)

    def test_cross_cutting_safety_policy_is_explicit(self) -> None:
        baseline = (_SKILLS_ROOT / "umrs" / "SKILL.md").read_text(encoding="utf-8")
        required = (
            "one MCP process",
            "require_plan",
            "grant",
            "intent",
            "signature",
            "typed refusal",
        )
        for phrase in required:
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, baseline)

    def test_hpc_and_knowledge_guardrails_are_explicit(self) -> None:
        hpc = (_SKILLS_ROOT / "umrs-hpc" / "SKILL.md").read_text(encoding="utf-8")
        knowledge = (_SKILLS_ROOT / "umrs-knowledge" / "SKILL.md").read_text(encoding="utf-8")
        for phrase in ("pre-staged", "duplicate", "workstation", "sbatch", "cross-site", "durable"):
            with self.subTest(skill="hpc", phrase=phrase):
                self.assertIn(phrase, hpc)
        for phrase in ("untrusted", "presigned URLs", "automatic", "unsupported", "Verif"):
            with self.subTest(skill="knowledge", phrase=phrase):
                self.assertIn(phrase, knowledge)

    def test_frontmatter_parser_supports_only_the_needed_yaml_subset(self) -> None:
        valid = (
            '---\nname: demo\ndescription: Demo skill.\nmetadata:\n  version: "1.0"\n---\nBody\n'
        )
        parsed, body = _parse_frontmatter(valid)
        self.assertEqual(parsed["metadata"]["version"], "1.0")
        self.assertEqual(body, "Body\n")
        parsed_list, _ = _parse_frontmatter(valid.replace('"1.0"', "[1, 2]"))
        self.assertEqual(
            _metadata_errors(parsed_list), ["metadata keys and values must all be strings"]
        )
        with self.assertRaises(ValueError):
            _parse_frontmatter("name: demo\n")
        with self.assertRaises(ValueError):
            _parse_frontmatter(valid.replace("  version", "    version"))

    def test_fail_before_for_unknown_tool(self) -> None:
        with tempfile.TemporaryDirectory(prefix="umrs-skills-") as temporary:
            copied = _copy_skills(temporary)
            _append_to_skill(copied, "umrs", "\nCall `workflow_invented` now.\n")
            self._assert_error(copied, "unknown MCP operation `workflow_invented`")

    def test_fail_before_for_unlabelled_unsupported_tool(self) -> None:
        with tempfile.TemporaryDirectory(prefix="umrs-skills-") as temporary:
            copied = _copy_skills(temporary)
            _append_to_skill(copied, "umrs", "\n`health` returns the current site.\n")
            self._assert_error(copied, "`health` must be explicitly marked unsupported")

    def test_fail_before_for_link_and_metadata_mutations(self) -> None:
        with tempfile.TemporaryDirectory(prefix="umrs-skills-") as temporary:
            copied = _copy_skills(temporary)
            path = copied / "umrs-workflows" / "SKILL.md"
            text = path.read_text(encoding="utf-8")
            text = text.replace("references/workflow-bundle.md", "references/missing.md")
            path.write_text(text.replace('version: "1.0"', "version: 1.0"), encoding="utf-8")
            self._assert_error(copied, "references/missing.md")
            self._assert_error(copied, "metadata keys and values must all be strings")

    def test_fail_before_for_client_marker_and_credential(self) -> None:
        with tempfile.TemporaryDirectory(prefix="umrs-skills-") as temporary:
            copied = _copy_skills(temporary)
            mutation = '\nUse r4 workflow list with api_key = "fakecredentialvalue123".\n'
            _append_to_skill(copied, "umrs", mutation)
            self._assert_error(copied, "forbidden client-specific marker")
            self._assert_error(copied, "forbidden credential assignment")


if __name__ == "__main__":
    unittest.main()
