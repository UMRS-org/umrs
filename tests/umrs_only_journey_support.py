"""Support for ``test_umrs_only_user_journey``.

The journey runs the real server and the real ``umrs-server admin`` and
``umrs`` commands as child processes against a real SeaweedFS and Postgres.

For throwaway services only. A run is kept apart from other runs on the same
services (scratch homes, a unique user and unique database names, free
ports, a server that listens on loopback only), and the teardown removes what
the run created and then checks that nothing is left. Three things reach past
the run all the same:

* Every server start sets the password of the cluster-wide Postgres role
  ``umrs_server_db_user`` to the superuser's password. The role has a fixed
  name and is never removed. A run refuses to start when the role already
  has another password, because another server depends on it then.
* The product's migrations create the cluster-wide roles ``umrs_api`` and
  ``umrs_infer`` when they are absent. They cannot log in, and they stay.
* A hard kill (SIGTERM, SIGKILL, or xdist ending a worker it had to
  interrupt) runs no teardown, or only its first part. A helper process
  still stops the server and deletes the copy of the object store admin
  key, but the run's databases, role, bucket and S3 user can stay. With
  xdist that includes a plain Ctrl-C: a worker gets ten seconds, and the
  product's delete command alone can take longer. Every such name holds
  ``journey`` and the run's eight hex digits.

The few steps no command covers are small named helpers. Each says which
missing product function it stands for.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any
from urllib.parse import quote, unquote, urlsplit

# All test-only names, and all set by the UMRS core job. The generic names a
# shell may hold for a live stack (POSTGRES_*, S3_*) never open the gate.
GATE_VARIABLES = (
    "UMRS_TEST_DB_URL",
    "UMRS_S3_CONFORMANCE_ENDPOINT",
    "UMRS_S3_CONFORMANCE_IAM_ENDPOINT",
    "UMRS_S3_CONFORMANCE_ACCESS_KEY",
    "UMRS_S3_CONFORMANCE_SECRET_KEY",
)

# The server's own database role: one fixed name for the whole cluster.
SERVER_ROLE = "umrs_server_db_user"
# The model's hidden size, so also the size of every stored vector.
VECTOR_SIZE = 32
# One stored object per line. The object name comes from the line's content,
# so two equal lines would be one object: every line must differ.
LINES = (
    "a new user adds four short lines",
    "each line becomes one stored object",
    "a small local model reads every line",
    "the vectors come back through export",
)
# Control port plus the eight data ports ``umrs login`` assumes after it.
PORT_BLOCK = 9
COMMAND_TIMEOUT_S = 180
SERVER_READY_TIMEOUT_S = 240
EXPORT_TIMEOUT_S = 180

# Runs in a helper process. The read ends when the test process is gone,
# however it died, or when the teardown is over. Neither the server nor the
# admin key file may outlive it. Any byte read means the server is already
# stopped, so its process id may belong to another program by now.
_WATCHDOG = """
import contextlib, os, signal, sys
if not sys.stdin.buffer.read():
    with contextlib.suppress(OSError):
        os.killpg(int(sys.argv[1]), signal.SIGKILL)
with contextlib.suppress(OSError):
    os.unlink(sys.argv[2])
"""


def missing_gate_variables() -> list[str]:
    """The gate variables this environment does not set."""
    return [name for name in GATE_VARIABLES if not os.environ.get(name)]


def gate_reason() -> str:
    """Why the journey does not run here: only the names that are missing."""
    missing = ", ".join(missing_gate_variables())
    return f"needs a throwaway Postgres and SeaweedFS; not set: {missing}"


@dataclass(frozen=True)
class Services:
    """Where the object store and the database are, and their admin keys.

    The two secrets stay out of the repr: pytest prints fixture values when
    a test fails.
    """

    s3_endpoint: str
    s3_access_key: str
    s3_secret_key: str = field(repr=False)
    iam_endpoint: str
    pg_host: str
    pg_port: str
    pg_user: str
    pg_password: str = field(repr=False)

    @classmethod
    def from_env(cls) -> Services:
        """Read the gate variables. Only the database name is not used."""
        env = os.environ
        database = urlsplit(env["UMRS_TEST_DB_URL"])
        return cls(
            s3_endpoint=env["UMRS_S3_CONFORMANCE_ENDPOINT"].strip().rstrip("/"),
            s3_access_key=env["UMRS_S3_CONFORMANCE_ACCESS_KEY"],
            s3_secret_key=env["UMRS_S3_CONFORMANCE_SECRET_KEY"],
            iam_endpoint=env["UMRS_S3_CONFORMANCE_IAM_ENDPOINT"].strip(),
            pg_host=database.hostname or "localhost",
            pg_port=str(database.port or 5432),
            pg_user=unquote(database.username or "postgres"),
            pg_password=unquote(database.password or ""),
        )

    def database_url(self, name: str) -> str:
        user, password = quote(self.pg_user, safe=""), quote(self.pg_password, safe="")
        return f"postgresql://{user}:{password}@{self.pg_host}:{self.pg_port}/{name}"


@dataclass
class Site:
    """One run: a scratch server install, one new user, and their names."""

    services: Services
    root: Path
    run_id: str
    control_port: int
    process: subprocess.Popen | None = None
    watchdog: subprocess.Popen | None = None
    log_handle: IO[bytes] | None = field(default=None, repr=False)

    @property
    def username(self) -> str:
        return f"journey{self.run_id}"

    @property
    def bucket_alias(self) -> str:
        # The alias ``user add`` gives the new user's default bucket.
        return f"{self.username}-text"

    @property
    def site_db(self) -> str:
        return f"journey_{self.run_id}_site"

    @property
    def umrs_db(self) -> str:
        return f"journey_{self.run_id}_umrs"

    @property
    def server_home(self) -> Path:
        return self.root / "server-home"

    @property
    def user_home(self) -> Path:
        return self.root / "user-home"

    @property
    def config_dir(self) -> Path:
        return self.server_home / ".config" / "umrs"

    @property
    def conf(self) -> Path:
        return self.config_dir / "conf_umrs.json"

    @property
    def admin_key_file(self) -> Path:
        return self.config_dir / "s3cfg_admin"

    @property
    def user_record(self) -> Path:
        return self.config_dir / "user_files" / f"{self.username}.json"

    @property
    def pid_file(self) -> Path:
        return self.config_dir / "umrs-server.pid"

    @property
    def server_log(self) -> Path:
        return self.root / "server.log"

    @property
    def model_dir(self) -> Path:
        return self.root / "tiny-encoder"

    @property
    def data_ports(self) -> tuple[int, int]:
        return self.control_port + 1, self.control_port + PORT_BLOCK - 1

    def server_env(self) -> dict[str, str]:
        """The server's and the administrator's environment, nothing inherited.

        Unique database names keep the run off the databases other tests
        use. Tunnel mode is the one setting that makes the server listen on
        loopback only; without it the control and data ports are open on
        every address, and this server checks no caller (auth type none).
        The journey needs neither the durable job runtime (a scheduler for
        every job type) nor the HTTP sidecar (a fixed port and its own
        sweeps), so both are off. The model variables make a wrong model
        folder fail at once instead of trying the network with retries. The
        key folder is set because deleting a user removes key files there.
        """
        first, last = self.data_ports
        env = _home_env(self.server_home)
        env.update(
            S3_BACKEND="seaweedfs",
            S3_IAM_ENDPOINT_URL=self.services.iam_endpoint,
            DB_HOST=self.services.pg_host,
            DB_PORT=self.services.pg_port,
            DB_SUPERUSER=self.services.pg_user,
            DB_SUPERUSER_PASSWORD=self.services.pg_password,
            DB_UMRS_NAME=self.umrs_db,
            UMRS_JOBS_DB=self.site_db,
            UMRS_CONTROL_PORT=str(self.control_port),
            UMRS_DATA_PORT_RANGE=f"{first}-{last}",
            UMRS_TUNNEL_MODE="1",
            UMRS_ZMQ_AUTH_TYPE="none",
            UMRS_HTTP_SIDECAR_ENABLED="false",
            UMRS_DISABLE_DURABLE_RUNTIME="1",
            UMRS_POOL_MAX_WORKERS="2",
            UMRS_TRANSPORT_KEY_DIR=str(self.server_home / "transport-keys"),
            JWT_SECRET=f"journey-{self.run_id}-{'0' * 32}",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            UMRS_MODEL_LOAD_TIMEOUT_S="60",
            UMRS_MODEL_LOAD_ATTEMPTS="1",
            UMRS_MODEL_LOAD_BACKOFF_S="0",
            UMRS_MODEL_LOAD_COOLDOWN_S="0",
        )
        return env

    def user_env(self) -> dict[str, str]:
        """The new user's environment: a home of their own and no admin token."""
        return _home_env(self.user_home)

    def admin(self, *args: str) -> subprocess.CompletedProcess:
        """Run ``umrs-server admin ...`` as the administrator."""
        argv = [_script("umrs-server"), "admin", *args]
        return run_command(argv, self.server_env(), self.server_home)

    def umrs(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run ``umrs ...`` as the new user."""
        argv = [_script("umrs"), *args]
        return run_command(argv, self.user_env(), self.user_home, check=check)

    def log_tail(self, lines: int = 60) -> str:
        """The end of the server log, for failure messages only."""
        if not self.server_log.exists():
            return "(no server log)"
        text = self.server_log.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-lines:])


def new_site(root: Path, services: Services) -> Site:
    """Name one run and make its two scratch homes."""
    site = Site(
        services=services,
        root=root,
        run_id=secrets.token_hex(4),
        control_port=free_port_block(PORT_BLOCK),
    )
    for home in (site.server_home, site.user_home):
        (home / "tmp").mkdir(parents=True)
    return site


def _home_env(home: Path) -> dict[str, str]:
    """A child environment that sees only its own scratch home."""
    scripts = str(Path(sys.executable).parent)
    return {
        "PATH": os.pathsep.join([scripts, os.environ.get("PATH", os.defpath)]),
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local" / "share"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_STATE_HOME": str(home / ".local" / "state"),
        "TMPDIR": str(home / "tmp"),
        "PYTHONUNBUFFERED": "1",
    }


def _script(name: str) -> str:
    """The installed console script, next to this interpreter first."""
    scripts = str(Path(sys.executable).parent)
    search = os.pathsep.join([scripts, os.environ.get("PATH", os.defpath)])
    found = shutil.which(name, path=search)
    assert found, f"the {name!r} command is not installed in this environment"
    return found


def _as_text(output: str | bytes | None) -> str:
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    return output or ""


def run_command(
    argv: list[str], env: dict[str, str], cwd: Path, *, check: bool = True
) -> subprocess.CompletedProcess:
    """Run one command with a time limit; a failure shows what it printed.

    A failure names only the first words of the command. Later words can be
    a login token, and the text ends up in the test report.
    """
    shown = " ".join(argv[:4])
    try:
        result = subprocess.run(
            argv,
            env=env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=COMMAND_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        # ``from None``: the original error text holds the full command line.
        raise AssertionError(
            f"{shown} ... did not end within {COMMAND_TIMEOUT_S}s\n"
            f"stdout:\n{_as_text(exc.stdout)}\nstderr:\n{_as_text(exc.stderr)}"
        ) from None
    if check:
        assert result.returncode == 0, (
            f"{shown} ... exited {result.returncode}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return result


def free_port_block(size: int) -> int:
    """First port of a free block of ``size`` ports.

    A random start outside the usual ephemeral range, so runs in parallel
    workers rarely look at the same block.
    """
    for _ in range(100):
        first = 20000 + secrets.randbelow(12000)
        if all(_port_is_free(first + offset) for offset in range(size)):
            return first
    raise RuntimeError(f"no free block of {size} ports found")


def _port_is_free(port: int) -> bool:
    for host in ("127.0.0.1", ""):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind((host, port))
            except OSError:
                return False
    return True


def wait_for(condition: Callable[[], Any], timeout_s: float, what: str) -> Any:
    """Poll ``condition`` until it returns something true, or fail with ``what``."""
    deadline = time.monotonic() + timeout_s
    while True:
        value = condition()
        if value:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out after {timeout_s:.0f}s waiting for {what}")
        time.sleep(1.0)


def build_tiny_encoder(folder: Path) -> None:
    """Save a random one-layer encoder and its tokenizer into ``folder``.

    A real model path without a download: the server loads it like any local
    model. The tokenizer is a fast one with a real length limit because the
    text chunker asks for character offsets and reads that limit.
    """
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    words = sorted({word for line in LINES for word in line.split()})
    vocab = {token: index for index, token in enumerate(["[PAD]", "[UNK]", *words])}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        model_max_length=64,
    ).save_pretrained(folder)
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=VECTOR_SIZE,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(folder)


def write_site_files(site: Site) -> None:
    """Write the server config and the administrator's S3 key file.

    Stands for a missing product function: no command creates the first
    ``conf_umrs.json`` of a new server install.
    """
    site.config_dir.mkdir(parents=True)
    host = site.services.s3_endpoint.split("://", 1)[-1]
    site.admin_key_file.write_text(
        "[default]\n"
        f"host_base = {host}\n"
        f"host_bucket = {host}\n"
        "bucket_location = us-east-1\n"
        f"use_https = {site.services.s3_endpoint.startswith('https://')}\n"
        "check_ssl_certificate = False\n"
        f"access_key = {site.services.s3_access_key}\n"
        f"secret_key = {site.services.s3_secret_key}\n",
        encoding="utf-8",
    )
    site.admin_key_file.chmod(0o600)
    conf = {"admin_s3_configuration_file": str(site.admin_key_file), "users": []}
    site.conf.write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8")


def _connect(services: Services, user: str) -> Any:
    """Open a connection as ``user`` with the superuser's password."""
    import psycopg2

    return psycopg2.connect(
        host=services.pg_host,
        port=services.pg_port,
        user=user,
        password=services.pg_password,
        dbname="postgres",
        connect_timeout=10,
    )


@contextlib.contextmanager
def _superuser(services: Services) -> Iterator[Any]:
    """A cursor of the Postgres superuser, one statement per transaction."""
    conn = _connect(services, services.pg_user)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            yield cur
    finally:
        conn.close()


def _database_statement(services: Services, statement: str, name: str) -> None:
    from psycopg2 import sql

    with _superuser(services) as cur:
        cur.execute(sql.SQL(statement).format(sql.Identifier(name)))


def refuse_a_postgres_in_use(services: Services) -> None:
    """Fail before this run changes a password another server depends on.

    Stands for a missing product function: the server's database role has
    one fixed name for the whole cluster, and every server start sets its
    password again. On a Postgres that another UMRS server uses with its own
    password, starting this run's server would lock that server out. A role
    that is absent, or that already takes the password this run would set,
    is left as it is by the run.
    """
    import psycopg2

    with _superuser(services) as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (SERVER_ROLE,))
        if cur.fetchone() is None:
            return
    try:
        _connect(services, SERVER_ROLE).close()
    except psycopg2.OperationalError as exc:
        raise AssertionError(
            f"the role {SERVER_ROLE} on {services.pg_host}:{services.pg_port} does not take "
            "the password this run's server would set, so another UMRS server uses this "
            "Postgres. The journey is for throwaway services only and did not start.\n"
            f"login attempt: {str(exc).strip()}"
        ) from None


def create_site_database(site: Site) -> None:
    """Create the empty site database that ``admin migrate`` then fills.

    Stands for a missing product function: ``umrs-server admin migrate``
    needs the database to exist and no command creates it.
    """
    _database_statement(site.services, "CREATE DATABASE {}", site.site_db)


def migrate_site_database(site: Site) -> None:
    """Fill the site database with the product's own migrate command.

    The address goes in through the environment, not ``--db-url``: it holds
    the superuser's password, and a command line shows in the process list.
    """
    env = site.server_env()
    env["DATABASE_URL"] = site.services.database_url(site.site_db)
    run_command([_script("umrs-server"), "admin", "migrate"], env, site.server_home)


def set_bucket_model(site: Site) -> None:
    """Point the new user's bucket at the local model folder.

    Stands for a missing product function: no command chooses a bucket's
    model, and the default one needs a download from the network.
    """
    record = json.loads(site.user_record.read_text(encoding="utf-8"))
    model = record["experiences"][0]["modalities"][0]["model"]
    model["model_name"] = str(site.model_dir)
    model["vector_size"] = str(VECTOR_SIZE)
    site.user_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def hand_over_s3_key_file(site: Site) -> None:
    """Copy the user's S3 key file from the server to the user's config.

    Stands for a missing product function: nothing delivers this file to a
    client, so the administrator passes it on by hand.
    """
    name = f"s3cfg_{site.username}"
    target = site.user_home / ".config" / "umrs" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(site.config_dir / name, target)
    target.chmod(0o600)


def start_server(site: Site) -> None:
    """Start the real server and wait until it says it is ready.

    Ready means the PID file exists: the server writes it after loading
    every user's model, just before it takes commands.
    """
    site.log_handle = site.server_log.open("wb")
    site.process = subprocess.Popen(
        [_script("umrs-server"), "-c", str(site.conf)],
        env=site.server_env(),
        cwd=site.server_home,
        stdin=subprocess.DEVNULL,
        stdout=site.log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    site.watchdog = _start_watchdog(site.process.pid, site.admin_key_file)
    try:
        wait_for(lambda: _server_ready(site), SERVER_READY_TIMEOUT_S, "the server")
    except AssertionError as exc:
        raise AssertionError(f"{exc}\nserver log:\n{site.log_tail()}") from None


def _start_watchdog(server_pid: int, key_file: Path) -> subprocess.Popen:
    """Start the helper that cleans up when this process is gone.

    It kills the server and deletes the admin key file. The helper waits on
    a pipe whose other end only this process holds, so it also sees a hard
    kill, which runs no teardown. Its own session keeps a Ctrl-C at the
    terminal from stopping it first.
    """
    return subprocess.Popen(
        [sys.executable, "-c", _WATCHDOG, str(server_pid), str(key_file)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _server_ready(site: Site) -> bool:
    assert site.process is not None
    code = site.process.poll()
    # A server that stopped will never be ready: fail now, not at the deadline.
    assert code is None, f"the server exited with code {code} before it was ready"
    return site.pid_file.exists()


def stop_server(site: Site) -> None:
    """Kill the server and every process it started, at once.

    No clean exit: the server holds nothing worth keeping, and a slow stop
    can use up the time a parallel worker gets for its teardown. The helper
    stays: the admin key file is still needed, and this process can be
    killed before it deletes the file itself.
    """
    if site.process is not None:
        # The server runs in its own session, so its pid names its group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(site.process.pid, signal.SIGKILL)
        # Told before the wait: until then the process id cannot be used again.
        _tell_watchdog_server_is_gone(site)
        site.process.wait(timeout=30)
    if site.log_handle is not None:
        site.log_handle.close()


def _tell_watchdog_server_is_gone(site: Site) -> None:
    if site.watchdog is not None and site.watchdog.stdin is not None:
        with contextlib.suppress(OSError):
            site.watchdog.stdin.write(b"stopped")
            site.watchdog.stdin.flush()


def _delete_admin_key_file(site: Site) -> None:
    """Delete the admin key file and let the helper end."""
    site.admin_key_file.unlink(missing_ok=True)
    if site.watchdog is not None:
        site.watchdog.communicate(timeout=30)


def issue_token(site: Site) -> str:
    """The login token the administrator gives the new user."""
    result = site.admin(
        "--config", str(site.conf), "token", "generate-jwt",
        "--user", site.username, "--json",
    )  # fmt: skip
    return json.loads(result.stdout)["token"]


def exported_rows(path: Path) -> list[dict[str, str]]:
    """The rows of an exported CSV file; none when the file is not there."""
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def export_until(site: Site, target: Path, expected: int) -> list[dict[str, str]]:
    """Export the user's embeddings until ``expected`` rows are there.

    The server indexes after the upload command returns, so the user has to
    ask again. The exported file is the only thing looked at.
    """
    printed = ""

    def attempt() -> list[dict[str, str]]:
        nonlocal printed
        target.unlink(missing_ok=True)
        result = site.umrs("export_embeddings", site.bucket_alias, str(target), check=False)
        printed = result.stdout + result.stderr
        rows = exported_rows(target)
        return rows if len(rows) >= expected else []

    try:
        return wait_for(attempt, EXPORT_TIMEOUT_S, f"{expected} exported rows")
    except AssertionError as exc:
        raise AssertionError(
            f"{exc}\nlast export printed:\n{printed}\nserver log:\n{site.log_tail()}"
        ) from None


def _delete_user(site: Site) -> None:
    """Remove the user with the product's own command, when one was added.

    It removes the user's bucket, S3 identity, database and database role.
    """
    if site.user_record.exists():
        site.admin(
            "--config", str(site.conf), "--no-reload",
            "user", "delete", site.username, "--purge", "--deprovision", "--yes",
        )  # fmt: skip


def _object_store_clients(services: Services) -> tuple[Any, Any]:
    """S3 and IAM clients with the admin key, quick to give up."""
    import boto3
    from botocore.config import Config

    common = {
        "aws_access_key_id": services.s3_access_key,
        "aws_secret_access_key": services.s3_secret_key,
        "region_name": "us-east-1",
        "config": Config(connect_timeout=5, read_timeout=20, retries={"max_attempts": 2}),
    }
    return (
        boto3.client("s3", endpoint_url=services.s3_endpoint, **common),
        boto3.client("iam", endpoint_url=services.iam_endpoint, **common),
    )


def left_on_services(site: Site) -> list[str]:
    """What this run still has on the object store and in Postgres.

    Stands for a missing product function: ``user delete --purge
    --deprovision`` exits 0 when a removal failed (it only logs a warning),
    and by then it has deleted the user's record and key file. So the result
    has to be looked up; the exit code does not tell.
    """
    like = f"%{site.run_id}%"
    with _superuser(site.services) as cur:
        cur.execute(
            "SELECT 'database ' || datname FROM pg_database WHERE datname LIKE %s "
            "UNION ALL SELECT 'role ' || rolname FROM pg_roles WHERE rolname LIKE %s",
            (like, like),
        )
        found = [row[0] for row in cur.fetchall()]
    s3, iam = _object_store_clients(site.services)
    buckets = [bucket["Name"] for bucket in s3.list_buckets().get("Buckets", [])]
    users = [user["UserName"] for user in iam.list_users().get("Users", [])]
    found += [f"bucket {name}" for name in buckets if name.startswith(f"{site.username}.")]
    found += [f"S3 user {name}" for name in users if name == site.username]
    return found


@contextlib.contextmanager
def _deaf_to_ctrl_c() -> Iterator[None]:
    """Ignore Ctrl-C for a while; commands started meanwhile ignore it too.

    A Ctrl-C in the middle of the teardown would stop the product's delete
    command half way and leave the rest of the user on the services.
    """
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def remove_site(site: Site) -> None:
    """Stop the server, remove what this run created, and check it is gone.

    The two databases this run named and the copy of the object store admin
    key go whatever happened before, a failed step included. The role
    ``umrs_server_db_user`` stays: it has one name for the whole cluster, so
    another server may use it by now.
    """
    with _deaf_to_ctrl_c():
        _remove_from_services(site)


def _remove_from_services(site: Site) -> None:
    try:
        stop_server(site)
        _delete_user(site)
    finally:
        try:
            drop_site_databases(site)
        finally:
            _delete_admin_key_file(site)
    try:
        left = left_on_services(site)
    except Exception as exc:
        raise AssertionError(
            f"could not look up what {site.username} left on the services ({exc}); "
            "its bucket and S3 user may still be there"
        ) from exc
    assert not left, f"the teardown left these on the services: {', '.join(left)}"


def drop_site_databases(site: Site) -> None:
    """Drop both run databases, attempting the second even if the first fails.

    Stands for a missing product function: user deprovisioning removes the
    user's database, but no command removes the server and site databases.
    """
    statement = "DROP DATABASE IF EXISTS {} WITH (FORCE)"
    try:
        _database_statement(site.services, statement, site.umrs_db)
    finally:
        _database_statement(site.services, statement, site.site_db)
