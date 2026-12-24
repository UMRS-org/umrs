"""Entry point: ``python -m umrs.transfer`` (default 127.0.0.1:8445).

* ``UMRS_TRANSFER_UNSEAL_PRIVKEY_PATH``: the private half of the transfer
  recipient's keypair, a file mounted into this process alone. It must match
  ``UMRS_TRANSFER_SEAL_PUBKEY_B64``, the half the server seals with.
* ``UMRS_TRANSFER_TOKEN_PATH``: the secret shared with the server.
* The database, object store and site settings are the server's own.

A missing or mismatched key stops the start: a worker that cannot open a
credential would fail every import later, one by one.
"""

from __future__ import annotations

import os

import uvicorn

from umrs.security.seal import SealError, public_key_of
from umrs.security.source_seal import transfer_pubkey
from umrs.sources.worker_client import TOKEN_PATH_ENV, read_token

from .app import create_app
from .importer import Worker

PRIVKEY_PATH_ENV = "UMRS_TRANSFER_UNSEAL_PRIVKEY_PATH"


def read_privkey() -> str:
    """The private key, checked against the public half the server uses."""
    path = os.environ.get(PRIVKEY_PATH_ENV, "").strip()
    if not path:
        raise SealError(f"{PRIVKEY_PATH_ENV} not set")
    try:
        with open(path, encoding="utf-8") as handle:
            private = handle.read().strip()
    except (OSError, UnicodeDecodeError) as exc:
        raise SealError(f"the private key at {PRIVKEY_PATH_ENV} is unreadable") from exc
    if public_key_of(private) != transfer_pubkey():
        raise SealError("the private key is not the half of the server's public key")
    return private


def build_worker() -> Worker:
    from umrs.api.jobs import set_job_store
    from umrs.data_catalog.intake_uploads import PgIntakeUploadStore
    from umrs.data_catalog.provenance import set_provenance_pool
    from umrs.jobs.store import JobStore, configured_site_name
    from umrs.shared.pg import get_default_sync_pool
    from umrs.shared.storage.s3_config import get_s3_config

    from .store import TransferSourceStore

    privkey = read_privkey()
    pool = get_default_sync_pool()
    if pool is None:
        raise RuntimeError("the transfer worker requires the shared umrs_db pool")
    jobs = JobStore(pool)
    set_job_store(jobs)  # the intake completion queues OBJECT_VERIFY through it
    set_provenance_pool(pool)
    return Worker(
        pool=pool,
        jobs=jobs,
        sources=TransferSourceStore(pool),
        uploads=PgIntakeUploadStore(pool),
        default_store=get_s3_config(),
        privkey=privkey,
        site_name=configured_site_name(),
    )


def main() -> None:
    token = read_token()
    if not token:
        raise RuntimeError(f"{TOKEN_PATH_ENV} names no secret of 32 characters or more")
    uvicorn.run(
        create_app(build_worker(), token),
        host=os.environ.get("UMRS_TRANSFER_HOST", "127.0.0.1"),
        port=int(os.environ.get("UMRS_TRANSFER_PORT", "8445")),
        log_level="warning",
    )


if __name__ == "__main__":
    main()
