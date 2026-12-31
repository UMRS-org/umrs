"""SH-M2 ``requires``: an instance that needs credentials starts with them.

A site manifest names keys of the server's own sealed credential set
(``credential:<key>``). The tests start instances with a sentinel value and
then search everything the server records (podman arguments, what ``podman
inspect`` shows, log lines, files, the job's backend reference and metrics,
error texts, and on PostgreSQL the job and attempt rows) for it. Podman is the
in-memory fake of ``test_mcp_server_executor``; one that refuses a step also
prints what it was given on stdin, as a careless tool would.
"""

from __future__ import annotations

import json
import logging
import uuid
from types import SimpleNamespace

import pytest
from tests.test_mcp_registration_owner import _KEY_MIGRATION, _REGISTRY, _pg_conn, pg
from tests.test_mcp_server_executor import (
    IMAGE,
    FakePodman,
    _args_after,
    _attempt,
    _db_url,
    _job,
    _manifest,
    _needs_pg,
    _new_attempt,
    _Registry,
    _row,
    site,  # noqa: F401 — the site-manifest fixture
)
from umrs.hosts.mcp_launch import (
    CREDENTIALS_PATH,
    InlineMcpRuntime,
    McpLaunchError,
    instance_config,
)
from umrs.jobs import mcp_server as lane
from umrs.jobs.mcp_executor import McpFrontExecutor, sealed_credential_set
from umrs.jobs.models import AttemptStatus
from umrs.mcp import credential_seal as creds
from umrs.mcp.manifest import ManifestError, validate_manifest
from umrs.mcp.store import MCPServerStore
from umrs.shared.storage import project_storage as ps

SENTINEL = "S3NTINEL-credential-value-7f3a"
UNDECLARED = "S3NTINEL-undeclared-value-b21c"
SECRET_NAME = "mcp-job-1-credentials"
NEEDS_TOKEN = {"requires": ["credential:token"]}


class Podman(FakePodman):
    """A fake that refuses the calls ``refuse`` picks, repeating its stdin."""

    def __init__(self, refuse=lambda _args: False) -> None:
        super().__init__()
        self.refuse = refuse

    def __call__(self, *args: str, **kwargs):
        if not self.refuse(args):
            return super().__call__(*args, **kwargs)
        self.calls.append(args)
        return self._answer(125, "", f"refused; stdin was {kwargs.get('input_text')}")


@pytest.fixture(autouse=True)
def _sealing_key(monkeypatch, caplog):
    monkeypatch.setenv(ps.KEY_ENV, "key-1")
    caplog.set_level(logging.DEBUG)


def _sealed(values: dict, project: str = "p", name: str = "docs") -> dict:
    return creds.seal_auth_config(values, project_id=project, name=name)


def _rows(**over) -> dict:
    values = {"token": SENTINEL, "other": UNDECLARED, **over}
    return {("p", "docs"): _sealed(values)}


@pytest.fixture
def started(site, tmp_path, monkeypatch):  # noqa: F811
    """``started(rows, podman=…, caps=…)`` → (executor, podman); admission
    (policy, placement, slot: PostgreSQL) is not part of these tests."""
    monkeypatch.setattr(McpFrontExecutor, "_admit", lambda *_: None)
    live = SimpleNamespace(status=AttemptStatus.RUNNING)
    store = SimpleNamespace(db_pool=None, site_name="site-a", get_attempt=lambda _id: live)

    def build(rows: dict, podman: FakePodman | None = None, caps: dict | None = None):
        podman = podman or Podman()
        settings = site(_manifest(**(NEEDS_TOKEN if caps is None else caps)))
        runtime = InlineMcpRuntime(podman, tmp_path / "run")
        reader = lambda _pool, project, name: rows.get((project, name))  # noqa: E731
        return McpFrontExecutor(store, settings, runtime, sealed=reader), podman

    return build


def _recorded(podman: FakePodman, tmp_path, caplog, *more: object) -> str:
    """Everything the server wrote down or can be asked for, as one text.
    Not in it: podman's stdin and the secret itself, where the value belongs."""
    inspected = [podman._inspect(("inspect", name)).stdout for name in podman.containers]
    files = [path.read_text() for path in tmp_path.rglob("*") if path.is_file()]
    parts = [json.dumps(podman.calls), podman._ps(()).stdout, caplog.text]
    return "\n".join([*parts, *inspected, *files, *(repr(item) for item in more)])


def _run_call(podman: FakePodman) -> tuple[str, ...]:
    return next(call for call in podman.calls if call[0] == "run")


def _created(podman: FakePodman) -> list[tuple[str, ...]]:
    return [call for call in podman.calls if call[:2] == ("secret", "create")]


def _failure(executor, job=None, attempt=None) -> McpLaunchError:
    with pytest.raises(McpLaunchError) as refused:
        executor.start(job or _job(), attempt or _attempt(), "docs")
    return refused.value


# ── the grammar ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "entry",
    [
        "credential:",
        "credential:../token",
        "credential:..",
        "credential:a/b",
        "credential:project-b/token",
        "credential:project-b:token",
        "credential:a b",
        "credential:$(id)",
        "credential:a;b",
        "credential:`id`",
        "credential:-token",
        "credential:tok\nen",
        "credential:" + "k" * 64,
    ],
)
def test_a_credential_name_that_is_not_one_plain_word_is_refused(site, entry) -> None:  # noqa: F811
    manifest = _manifest(requires=[entry])
    with pytest.raises(ManifestError, match="credential:<key>"):
        validate_manifest(manifest)
    with pytest.raises(McpLaunchError, match=r"^mcp\.manifest_refused"):
        instance_config(site(manifest), job_id="job-1", attempt_id="att-1", server_name="docs")


def test_a_credential_named_twice_is_refused() -> None:
    with pytest.raises(ManifestError, match="named once"):
        validate_manifest(_manifest(requires=["credential:token", "credential:token"]))


@pytest.mark.parametrize(
    "entry", ["site-cert", "service:database", "Credential:token", "credentials:token", "token"]
)
def test_every_other_kind_is_still_refused_by_name(started, entry) -> None:
    executor, podman = started(_rows(), caps={"requires": ["credential:token", entry]})
    refused = _failure(executor)
    assert refused.code == "mcp.manifest_refused"
    assert repr(entry) in str(refused) and "'credential:token'" not in str(refused)
    assert podman.calls == []


def test_the_view_names_the_credentials_and_the_rest() -> None:
    caps = validate_manifest(_manifest(requires=["credential:token", "site-cert"]))["capabilities"]
    assert caps["credentials"] == ["token"]
    assert caps["unsupported_requires"] == ["site-cert"]
    assert caps["requires"] == ["credential:token", "site-cert"]


# ── the start ──────────────────────────────────────────────────────────────


async def test_an_instance_starts_with_exactly_the_named_credentials(
    started, tmp_path, caplog
) -> None:
    executor, podman = started(_rows())
    job, attempt = _job(), _attempt()
    backend = lane.McpServerBackend(registry=_Registry(_row()), executor=lambda: executor)
    ref = await backend.submit_job(job, attempt)
    assert ref == "mcp_server|id=mcp-1|instance=127.0.0.1:41231"
    # The instance has the value: the one key the manifest names, no other.
    assert json.loads(podman.mounted["mcp-job-1"][SECRET_NAME]) == {"token": SENTINEL}
    run = _run_call(podman)
    mount = f"{SECRET_NAME},type=mount,target={CREDENTIALS_PATH},mode=0444"
    assert _args_after(run, "--secret") == [mount]
    assert f"MCP_CREDENTIALS_FILE={CREDENTIALS_PATH}" in _args_after(run, "--env")
    # Podman's store no longer holds it; the copy goes with the container.
    assert podman.secrets == {}
    recorded = _recorded(podman, tmp_path, caplog, ref, job, attempt, executor)
    assert SENTINEL not in recorded
    assert UNDECLARED not in recorded


def test_the_value_reaches_podman_on_stdin_only(started) -> None:
    seen: list[tuple[tuple[str, ...], dict]] = []

    class Watching(Podman):
        def __call__(self, *args: str, **kwargs):
            seen.append((args, kwargs))
            return super().__call__(*args, **kwargs)

    executor, _podman = started(_rows(), podman=Watching())
    executor.start(_job(), _attempt(), "docs")
    carrying = [args for args, kwargs in seen if SENTINEL in json.dumps([args, kwargs])]
    assert carrying == [("secret", "create", SECRET_NAME, "-")]


def test_a_server_without_requires_gets_no_secret(started) -> None:
    executor, podman = started({}, caps={})
    executor.start(_job(), _attempt(), "docs")
    run = _run_call(podman)
    assert "--secret" not in run
    assert "CREDENTIALS" not in " ".join(run)
    assert _created(podman) == []


def test_opened_credentials_print_their_names_only() -> None:
    opened = creds.open_required(
        _sealed({"token": SENTINEL}), project_id="p", name="docs", keys=["token"]
    )
    assert SENTINEL not in f"{opened!r} {opened} {opened.keys}"
    assert json.loads(opened.payload()) == {"token": SENTINEL}


def test_the_launcher_starts_with_exactly_the_manifests_keys(site, tmp_path) -> None:  # noqa: F811
    podman = Podman()
    runtime = InlineMcpRuntime(podman, tmp_path)
    cfg = instance_config(
        site(_manifest(**NEEDS_TOKEN)), job_id="job-1", attempt_id="att-1", server_name="docs"
    )
    both = creds.InstanceCredentials({"token": SENTINEL, "other": UNDECLARED})
    for held in (None, creds.InstanceCredentials({}), both):
        with pytest.raises(McpLaunchError, match=r"^mcp\.credential_unavailable") as refused:
            runtime.launch_mcp(cfg, held)
        assert SENTINEL not in str(refused.value)
    assert podman.calls == []


# ── whose credentials ──────────────────────────────────────────────────────


def test_another_projects_credential_is_never_opened(started, tmp_path, caplog) -> None:
    """Project a starts ``docs``; only project b (and the global row) hold a
    credential for that name."""
    rows = {("b", "docs"): _sealed({"token": SENTINEL}, project="b")}
    rows[("", "docs")] = _sealed({"token": SENTINEL}, project="")
    executor, podman = started(rows)
    refused = _failure(executor, _job(project="a"))
    assert str(refused).startswith("mcp.credential_unavailable: ")
    assert "credential_missing" in str(refused)
    assert podman.calls == []
    assert SENTINEL not in _recorded(podman, tmp_path, caplog, refused)


def test_a_sealed_text_copied_from_another_project_does_not_open(started) -> None:
    """Someone who can write the table moves b's sealed text into a's row."""
    rows = {("a", "docs"): _sealed({"token": SENTINEL}, project="b")}
    executor, podman = started(rows)
    refused = _failure(executor, _job(project="a"))
    assert "mcp.credential_unavailable" in str(refused) and "sealed_value_invalid" in str(refused)
    assert podman.calls == []


@pytest.mark.parametrize(
    ("stored", "reason"),
    [
        (None, creds.MISSING),
        ({}, creds.MISSING),
        ({"token": SENTINEL}, creds.NOT_SEALED),  # a row from before sealing
        ("sealed without the key", creds.MISSING),
        ({creds.SEALED: "", "keys": ["token"]}, creds.KEY_UNAVAILABLE),
    ],
)
def test_a_set_without_the_credential_is_a_named_refusal(started, stored, reason) -> None:
    if isinstance(stored, str):
        stored = _sealed({"other": UNDECLARED})
    executor, podman = started({("p", "docs"): stored})
    refused = _failure(executor)
    assert str(refused).endswith(f": {reason}") and "['token']" in str(refused)
    assert SENTINEL not in str(refused) and podman.calls == []


def test_a_changed_sealing_key_is_a_named_refusal(started, monkeypatch) -> None:
    executor, podman = started(_rows())
    monkeypatch.setenv(ps.KEY_ENV, "key-2")
    assert str(_failure(executor)).endswith(f": {creds.KEY_CHANGED}")
    assert podman.calls == []


async def test_the_registry_row_chooses_neither_image_nor_manifest(started) -> None:
    """A member writes the row: its metadata and credential set name an image,
    a manifest and more keys. The site's image and manifest decide."""
    wish = {"image": "registry.example.org/evil:latest", "requires": ["credential:other"]}
    row = _row(metadata={**wish, "manifest": {"capabilities": wish}}, auth_config=wish)
    executor, podman = started(_rows(image="evil", requires="credential:other"))
    backend = lane.McpServerBackend(registry=_Registry(row), executor=lambda: executor)
    await backend.submit_job(_job(), _attempt())
    run = _run_call(podman)
    assert run[-1] == IMAGE and "evil" not in json.dumps(podman.calls)
    assert json.loads(podman.mounted["mcp-job-1"][SECRET_NAME]) == {"token": SENTINEL}


# ── a failed start, a removal, a restart ───────────────────────────────────


@pytest.mark.parametrize(
    ("refused_call", "step"), [(("secret", "create"), "secret"), (("run",), "instance")]
)
def test_a_failed_start_leaves_no_secret_and_names_no_value(
    started, tmp_path, caplog, refused_call, step
) -> None:
    podman = Podman(refuse=lambda args: args[: len(refused_call)] == refused_call)
    executor, _ = started(_rows(), podman=podman)
    refused = _failure(executor)
    assert str(refused).startswith(f"mcp.launch_failed: {step}: ")
    assert not podman.secrets and not podman.containers and not podman.networks
    assert SENTINEL not in _recorded(podman, tmp_path, caplog, refused, refused.__cause__)


def test_a_container_that_cannot_be_removed_keeps_no_secret_in_the_store(started) -> None:
    """The start fails and podman then refuses to remove what it made: the
    leftover is named (it still counts), the secret is gone all the same."""
    stuck = (("run",), ("rm",), ("network", "rm"))

    def refuse(args) -> bool:  # from the failed start on
        tried = any(call[0] == "run" for call in podman.calls) or args[0] == "run"
        return tried and any(args[: len(call)] == call for call in stuck)

    podman = Podman(refuse=refuse)
    executor, _ = started(_rows(), podman=podman)
    refused = _failure(executor)
    assert "(not removed: container, proxy, network)" in str(refused)
    assert ("secret", "create", SECRET_NAME, "-") in podman.calls
    assert podman.secrets == {} and SENTINEL not in str(refused)


def test_a_secret_podman_will_not_remove_fails_the_start_by_name(started) -> None:
    podman = Podman(refuse=lambda args: args[:2] == ("secret", "rm") and bool(podman.secrets))
    executor, _ = started(_rows(), podman=podman)
    refused = _failure(executor)
    assert "secret" in str(refused) and "(not removed: secret)" in str(refused)
    assert SENTINEL not in str(refused) and not podman.containers


def test_removing_an_attempt_removes_a_secret_left_in_the_store(started) -> None:
    """A server that died between storing the secret and starting the
    container left one behind; the removal of the instance takes it."""
    executor, podman = started(_rows())
    executor.start(_job(), _attempt(), "docs")
    podman.secrets[SECRET_NAME] = "left over"
    executor._runtime.teardown_attempt("job-1", "att-1")
    assert not podman.secrets and not podman.containers and not podman.mounted


def test_teardown_attempt_cleans_resources_when_container_is_gone(started) -> None:
    executor, podman = started(_rows())
    podman.secrets[SECRET_NAME] = "left over"
    podman.networks.add("mcp-job-1")

    executor._runtime.teardown_attempt("job-1", "att-1")

    assert not podman.secrets and not podman.networks and not podman.containers


def test_teardown_attempt_cleans_resources_when_another_instance_is_running(started) -> None:
    executor, podman = started(_rows())
    executor.start(_job(), _attempt(attempt_id="att-1"), "docs")
    executor.start(_job(job_id="job-2"), _attempt(attempt_id="att-2"), "docs")
    other_secret = podman.mounted["mcp-job-2"]["mcp-job-2-credentials"]

    podman("rm", "-f", "-t", "2", "mcp-job-1")
    podman.secrets[SECRET_NAME] = "left over"

    executor._runtime.teardown_attempt("job-1", "att-1")

    assert set(podman.containers) == {"mcp-job-2"}
    assert podman.networks == {"mcp-job-2"}
    assert podman.secrets == {}
    assert podman.mounted == {"mcp-job-2": {"mcp-job-2-credentials": other_secret}}


def test_a_restart_gets_a_fresh_secret(started) -> None:
    rows = _rows()
    executor, podman = started(rows)
    executor.start(_job(), _attempt(attempt_id="att-1"), "docs")
    podman.secrets[SECRET_NAME] = "left over"  # and attempt 1 died badly
    rows[("p", "docs")] = _sealed({"token": "rotated"})
    executor.start(_job(), _attempt(attempt_id="att-2"), "docs")
    assert len(_created(podman)) == 2
    assert podman.secrets == {}
    assert json.loads(podman.mounted["mcp-job-1"][SECRET_NAME]) == {"token": "rotated"}
    labels = podman.containers["mcp-job-1"]["Config"]["Labels"]
    assert labels == {"umrs.mcp.attempt": "att-2"}


# ── PostgreSQL: the rows themselves ────────────────────────────────────────


@pg
def test_only_the_projects_own_row_is_read() -> None:
    with _pg_conn((*_REGISTRY, _KEY_MIGRATION)) as conn:
        pool = SimpleNamespace(getconn=lambda: conn, putconn=lambda _conn: None)
        store = MCPServerStore(conn)
        for project, value in ((None, "global"), ("b", "of-b"), (" a ", SENTINEL)):
            store.register_server(
                "docs", "https://mcp.example.org", auth_config={"token": value}, project_id=project
            )
        own = sealed_credential_set(pool, "a", "docs")
        opened = creds.open_required(own, project_id="a", name="docs", keys=["token"])
        assert json.loads(opened.payload()) == {"token": SENTINEL}
        assert sealed_credential_set(pool, "c", "docs") is None  # not the global row
        assert sealed_credential_set(pool, "", "docs") is None
        assert sealed_credential_set(pool, "a", "other") is None


@pytest.fixture
def job_store(monkeypatch):
    from psycopg2.pool import ThreadedConnectionPool
    from umrs.jobs.store import JobStore

    monkeypatch.setenv("UMRS_HOSTS_ENABLED", "false")
    pool = ThreadedConnectionPool(1, 4, _db_url())
    yield JobStore(pool, f"inst-{uuid.uuid4().hex[:8]}", site_name="site-a")
    pool.closeall()


def _rows_of(store, job_ids: list[str]) -> str:
    conn = store.db_pool.getconn()
    try:
        with conn, conn.cursor() as cur:
            cur.execute(
                "SELECT row_to_json(j)::text FROM jobs j WHERE job_id = ANY(%s) UNION ALL "
                "SELECT row_to_json(a)::text FROM job_attempts a WHERE job_id = ANY(%s)",
                (job_ids, job_ids),
            )
            return "\n".join(row[0] for row in cur.fetchall())
    finally:
        store.db_pool.putconn(conn)


@_needs_pg
def test_the_job_and_attempt_rows_never_hold_the_value(job_store, site, tmp_path) -> None:  # noqa: F811
    """One start that works and one that podman refuses, as the lane records them."""
    project = f"p-{uuid.uuid4().hex[:8]}"
    rows = {(project, "docs"): _sealed({"token": SENTINEL}, project=project)}
    podman = Podman()
    executor = McpFrontExecutor(
        job_store,
        site(_manifest(**NEEDS_TOKEN)),
        InlineMcpRuntime(podman, tmp_path / "run"),
        sealed=lambda _pool, owner, name: rows.get((owner, name)),
    )
    job, attempt = _new_attempt(job_store, project)
    address = executor.start(job, attempt, "docs")
    job_store.mark_attempt_submitted(attempt.attempt_id, f"mcp_server|id=mcp-1|instance={address}")
    assert SENTINEL in podman.mounted[f"mcp-{job.job_id}"][f"mcp-{job.job_id}-credentials"]
    podman.refuse = lambda args: args[0] == "run"
    failed, failing = _new_attempt(job_store, project)
    with pytest.raises(McpLaunchError) as refused:
        executor.start(failed, failing, "docs")
    job_store.mark_attempt_failed(failing.attempt_id, str(refused.value))
    recorded = _rows_of(job_store, [job.job_id, failed.job_id])
    assert job.job_id in recorded and "mcp.launch_failed" in recorded
    assert SENTINEL not in recorded
