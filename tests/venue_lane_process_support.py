"""Picklable in-process fakes for the supervised venue-lane regression."""

from __future__ import annotations

import os
from types import SimpleNamespace

from umrs.jobs.scheduler import Scheduler
from umrs.server import durable_job_runtime as runtime_module
from umrs.server.durable_job_runtime import DurableJobRuntime


class ClaimStore:
    """A job store whose first synchronous claim waits for a parent gate."""

    def __init__(self, events, venue: str, first_claim_gate) -> None:
        self.events = events
        self.venue = venue
        self.first_claim_gate = first_claim_gate
        self.umrs_instance_id = f"test-{venue}-{os.getpid()}"
        self._first_claim = True

    def _event(self, name: str) -> dict[str, object]:
        return {
            "event": name,
            "venue": self.venue,
            "pid": os.getpid(),
            "env_venue": os.environ.get("UMRS_VENUE"),
            "site_config": os.environ.get("UMRS_SITE_CONFIG"),
            "venues_file": os.environ.get("UMRS_VENUES_FILE"),
            "disable_runtime": os.environ.get("UMRS_DISABLE_DURABLE_RUNTIME"),
            "claim_gate_open": self.first_claim_gate.is_set(),
        }

    def claim_next_jobs(self, limit: int = 10) -> list[str]:
        del limit
        if not self._first_claim:
            return []
        self._first_claim = False
        self.events.put(self._event("claim-entered"))
        if not self.first_claim_gate.wait(20.0):
            raise TimeoutError(f"timed out releasing {self.venue} claim")
        self.events.put(self._event("claimed"))
        return []


def _no_backend(job_type):
    del job_type
    return None


class ClaimService:
    """The durable service seam backed by the real Scheduler."""

    def __init__(self, db_pool, job_store, venue_names) -> None:
        del db_pool, venue_names
        self.job_service = SimpleNamespace(job_store=job_store)
        self.scheduler = Scheduler(
            job_store=job_store,
            backend_factory=_no_backend,
            poll_interval=0.01,
        )

    async def startup(self) -> None:
        await self.scheduler.start()

    async def shutdown(self, timeout: float = 10.0) -> None:
        await self.scheduler.stop(timeout)


def _ignore(*_args, **_kwargs) -> None:
    return None


def _install_child_fakes(store: ClaimStore) -> None:
    """Replace only external resources; retain the production runtime factory."""
    import umrs.api.catalog_store as catalog_store
    import umrs.data_catalog.provenance as provenance
    import umrs.extensions as extensions
    import umrs.extensions.seams as seams
    import umrs.orchestrator.detection as detection

    def initialize_store(pool):
        del pool
        return store

    runtime_module.DurableOrchestrationService = ClaimService
    runtime_module._initialize_direct_stores = initialize_store
    runtime_module.build_durable_job_db_pool_from_env = _ignore
    catalog_store.init_catalog_meta_store = _ignore
    provenance.set_provenance_pool = _ignore
    extensions.get_extension_context = _ignore
    seams.run_extension_startups = _ignore
    detection.detect_backend = lambda: SimpleNamespace(backend="test")


class ClaimRuntimeFactory:
    """Construct the real runtime around process-local external-resource fakes."""

    def __init__(self, events, claim_gates) -> None:
        self.events = events
        self.claim_gates = claim_gates

    def __call__(self, *, venue_names: list[str]) -> DurableJobRuntime:
        if venue_names != [os.environ.get("UMRS_VENUE")]:
            raise AssertionError(f"lane received wrong venues: {venue_names!r}")
        # The outer test deliberately exports the disable switch. A supervised
        # lane must explicitly remove that inherited test setting before using
        # the production runtime factory.
        os.environ.pop("UMRS_DISABLE_DURABLE_RUNTIME", None)
        venue = venue_names[0]
        store = ClaimStore(self.events, venue, self.claim_gates[venue])
        _install_child_fakes(store)
        runtime = runtime_module.start_durable_job_runtime_from_env(venue_names=venue_names)
        if not isinstance(runtime, DurableJobRuntime):
            raise AssertionError("the production factory did not start a durable runtime")
        return runtime


class ClaimLaneEntrypoint:
    """Picklable supervisor entrypoint that runs the real spawned-lane path."""

    def __init__(self, events, claim_gates) -> None:
        self.events = events
        self.claim_gates = claim_gates

    def __call__(self) -> None:
        runtime_module.run_venue_lane_from_env(
            runtime_factory=ClaimRuntimeFactory(self.events, self.claim_gates)
        )
