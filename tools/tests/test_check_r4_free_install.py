"""Focused unit tests for the R4-free installation acceptance tool."""

from __future__ import annotations

import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.check_r4_free_install import (
    CLIENT_IMPORTS,
    INSTALLED_PROBE,
    MOVED_PROTOCOL_MODULES,
    SERVER_APP_PROBE,
    SERVER_IMPORTS,
    _argument_parser,
    _assert_no_r4_install_artifacts,
    _venv_program,
    main,
    metadata_problems,
    preflight_problems,
    run_client_acceptance,
    run_server_acceptance,
    source_import_problems,
    source_tree_problems,
)


class PreflightTestCase(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def metadata(self, dependencies: list[str], extras: dict[str, list[str]]) -> list[str]:
        pyproject = self.root / "src" / "pyproject.toml"
        pyproject.parent.mkdir(parents=True, exist_ok=True)
        dependency_lines = "\n".join(f'    "{item}",' for item in dependencies)
        extra_lines = "\n".join(
            f'{name} = ["{requirements[0]}"]' for name, requirements in extras.items()
        )
        pyproject.write_text(
            "[project]\n"
            'name = "fixture"\n'
            "dependencies = [\n"
            f"{dependency_lines}\n"
            "]\n"
            "[project.optional-dependencies]\n"
            f"{extra_lines}\n",
            encoding="utf-8",
        )
        return metadata_problems(pyproject)

    def source(self, source: str) -> list[str]:
        return source_import_problems(textwrap.dedent(source), Path("src/umrs/fixture.py"))

    def clean_tree(self) -> None:
        self.metadata(["umrs-protocol>=0.3"], {"client": ["httpx"]})
        source = self.root / "src" / "umrs"
        source.mkdir(parents=True)
        (source / "clean.py").write_text("from umrs_protocol import errors\n", encoding="utf-8")
        image = self.root / "docker" / "server-image"
        image.mkdir(parents=True)
        (image / "smoke.py").write_text("import umrs\n", encoding="utf-8")


class ForbiddenMetadataTests(PreflightTestCase):
    def test_base_dependencies_reject_every_normalized_r4_distribution(self) -> None:
        forbidden = (
            "r4>=1",
            "R4[client]",
            "r4_contracts>=0.1",
            "R4.Contracts",
            "r4_mcp>=1",
            "R4.MCP",
            "umrs-r4>=0.3",
            "UMRS_R4",
            "Umrs.R4",
            "umrs-r4 @ https://example.invalid/umrs_r4.whl",
        )
        for requirement in forbidden:
            with self.subTest(requirement=requirement):
                problems = self.metadata([requirement], {})
                self.assertTrue(problems)
                self.assertIn("project.dependencies", problems[0])
                self.assertIn("remove the R4 dependency", problems[0])

    def test_every_extra_is_checked(self) -> None:
        problems = self.metadata(
            ["umrs-protocol>=0.3"],
            {
                "client": ["r4-contracts>=0.3"],
                "server": ["r4-mcp>=0.3"],
                "integration": ["umrs-r4>=0.3"],
            },
        )
        self.assertEqual(len(problems), 3)
        self.assertIn("optional-dependencies.client", problems[0])
        self.assertIn("optional-dependencies.server", problems[1])
        self.assertIn("optional-dependencies.integration", problems[2])

    def test_similar_distribution_prefixes_are_not_false_positives(self) -> None:
        dependencies = [
            "r4-client",
            "r4foo",
            "r4-contracts-helper",
            "r4_mcp_helper",
            "umrs-r4-helper",
        ]
        self.assertEqual(self.metadata(dependencies, {}), [])


class ForbiddenSourceTests(PreflightTestCase):
    def test_static_and_function_local_imports_are_rejected(self) -> None:
        problems = self.source(
            """
            import r4
            from r4_contracts.recipes import Recipe

            def lazy_client():
                from r4_mcp.client import Client
                return Client

            def lazy_bridge():
                import umrs_r4.bridge
            """
        )
        self.assertEqual(len(problems), 4)
        self.assertTrue(any("r4_contracts.recipes" in problem for problem in problems))
        self.assertTrue(any(problem.startswith("src/umrs/fixture.py:6:") for problem in problems))

    def test_literal_dynamic_imports_are_rejected(self) -> None:
        problems = self.source(
            """
            import importlib
            from importlib import import_module
            import pytest

            def load_plugins():
                importlib.import_module("r4_contracts.recipes")
                import_module("r4.client")
                pytest.importorskip("r4_mcp.security")
                return __import__("umrs_r4.bridge")
            """
        )
        self.assertEqual(len(problems), 4)
        self.assertTrue(all("dynamic import" in problem for problem in problems))

    def test_prefixes_nonliteral_names_and_protocol_imports_are_accepted(self) -> None:
        problems = self.source(
            """
            import importlib
            import r4_tools
            from r4ish import client
            from r4_contracts_helpers import recipes
            from umrs_protocol import errors

            def indirect(name):
                return importlib.import_module(name)
            """
        )
        self.assertEqual(problems, [])

    def test_scan_covers_core_image_python(self) -> None:
        source = self.root / "src" / "umrs"
        image = self.root / "docker" / "server-image"
        source.mkdir(parents=True)
        image.mkdir(parents=True)
        (source / "clean.py").write_text("import umrs_protocol\n", encoding="utf-8")
        smoke = image / "smoke.py"
        smoke.write_text("def check():\n    import r4_contracts.hpc_gate\n", encoding="utf-8")
        problems = source_tree_problems(self.root)
        self.assertEqual(len(problems), 1)
        self.assertIn(str(smoke), problems[0])

    def test_clean_checkout_passes_combined_preflight(self) -> None:
        self.clean_tree()
        self.assertEqual(preflight_problems(self.root), [])

    def test_preflight_failure_prevents_venv_creation(self) -> None:
        with (
            patch("tools.check_r4_free_install.preflight_problems", return_value=["forbidden"]),
            patch("tools.check_r4_free_install.tempfile.TemporaryDirectory") as temporary,
        ):
            result = main(["client"])
        self.assertEqual(result, 1)
        temporary.assert_not_called()


class AcceptanceCommandTests(PreflightTestCase):
    def test_argument_parser_accepts_both_installation_modes(self) -> None:
        for mode in ("client", "server"):
            with self.subTest(mode=mode):
                self.assertEqual(_argument_parser().parse_args([mode]).mode, mode)

    def commands_for(self, runner):
        scratch = self.root / "acceptance"
        scratch.mkdir()
        with patch("tools.check_r4_free_install._run_step") as run_step:
            runner(self.root, "/python", scratch)
        commands = [call.args[0] for call in run_step.call_args_list]
        return scratch, commands, run_step.call_args_list

    def test_client_fresh_install_check_help_and_import_sequence(self) -> None:
        scratch, commands, _ = self.commands_for(run_client_acceptance)
        python = str(_venv_program(scratch / "venv", "python"))
        imports = [*CLIENT_IMPORTS, *(f"umrs_protocol.{n}" for n in MOVED_PROTOCOL_MODULES)]
        self.assertEqual(
            commands,
            [
                ["/python", "-m", "venv", str(scratch / "venv")],
                [python, "-m", "pip", "install", "-e", "./protocol", "-e", "./src[client]"],
                [python, "-m", "pip", "check"],
                [str(_venv_program(scratch / "venv", "umrs")), "--help"],
                [python, "-I", "-c", INSTALLED_PROBE, str(self.root.resolve()), *imports],
            ],
        )

    def test_server_checks_help_imports_and_app_without_lifespan(self) -> None:
        scratch, commands, calls = self.commands_for(run_server_acceptance)
        python = str(_venv_program(scratch / "venv", "python"))
        imports = [
            *CLIENT_IMPORTS,
            *SERVER_IMPORTS,
            *(f"umrs_protocol.{n}" for n in MOVED_PROTOCOL_MODULES),
        ]
        self.assertEqual(len(commands), 7)
        self.assertEqual(
            commands[1],
            [
                python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "-r",
                "./docker/server-image/torch-cpu.lock.txt",
            ],
        )
        self.assertEqual(
            commands[2],
            [python, "-m", "pip", "install", "-e", "./protocol", "-e", "./src[server]"],
        )
        self.assertEqual(commands[3], [python, "-m", "pip", "check"])
        self.assertEqual(
            commands[4], [str(_venv_program(scratch / "venv", "umrs-server")), "--help"]
        )
        self.assertEqual(
            commands[5],
            [python, "-I", "-c", INSTALLED_PROBE, str(self.root.resolve()), *imports],
        )
        self.assertEqual(commands[6], [python, "-I", "-c", SERVER_APP_PROBE])
        self.assertEqual(calls[-1].args[3]["UMRS_EXTENSIONS"], "")

    def test_server_app_probe_drops_ambient_database_and_extensions(self) -> None:
        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql://must-not-be-used", "UMRS_EXTENSIONS": "r4"},
        ):
            _, _, calls = self.commands_for(run_server_acceptance)
        app_env = calls[-1].args[3]
        self.assertNotIn("DATABASE_URL", app_env)
        self.assertNotIn("r4", app_env["UMRS_EXTENSIONS"])
        self.assertEqual(app_env["HF_HUB_OFFLINE"], "1")


class InstalledProbeTests(PreflightTestCase):
    def test_probe_rejects_normalized_umrs_r4_distribution(self) -> None:
        distribution = SimpleNamespace(metadata={"Name": "UMRS_r4"})
        with (
            patch("importlib.metadata.distributions", return_value=[distribution]),
            patch.object(sys, "argv", ["installed-probe", str(self.root)]),
            self.assertRaisesRegex(AssertionError, "umrs-r4"),
        ):
            _assert_no_r4_install_artifacts()

    def test_probe_rejects_an_import_root_without_distribution_metadata(self) -> None:
        installed = [
            SimpleNamespace(metadata={"Name": "umrs"}),
            SimpleNamespace(metadata={"Name": "umrs-protocol"}),
        ]
        with (
            patch("importlib.metadata.distributions", return_value=installed),
            patch(
                "importlib.util.find_spec",
                side_effect=lambda name: object() if name == "r4" else None,
            ),
            patch.object(sys, "argv", ["installed-probe", str(self.root)]),
            self.assertRaisesRegex(AssertionError, "import root"),
        ):
            _assert_no_r4_install_artifacts()

    def test_all_seventeen_protocol_modules_are_required(self) -> None:
        self.assertEqual(len(MOVED_PROTOCOL_MODULES), 17)
        self.assertEqual(len(set(MOVED_PROTOCOL_MODULES)), 17)
        self.assertIn("endpoint_policy", MOVED_PROTOCOL_MODULES)


if __name__ == "__main__":
    unittest.main()
