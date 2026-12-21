"""``GET /umrs/buckets/{bucket}/status``: the object pipeline's view of one
bucket over HTTPS, from the store the ZeroMQ STATUS command reads."""

from __future__ import annotations

import pytest
from pipeline_http_fakes import IMAGES, OWNER, TEXTS, bucket_entry, client, make_pipeline
from umrs.api import buckets as buckets_api
from umrs.core.UMRSThreads import ThreadStatus
from umrs.server.provisioning import reconcile_status_on_startup

KEY = "PROCESS_OBJECTS"
CODE = "x-platform-error-code"


@pytest.fixture
def pipeline(monkeypatch):
    stack = make_pipeline(
        monkeypatch,
        {IMAGES: bucket_entry(IMAGES, num_objects=7), TEXTS: bucket_entry(TEXTS)},
    )
    yield stack
    stack.backend.release.set()
    stack.threads.close()


def _work(status, updated_at, bucket=IMAGES, **counts):
    return {"bucket": bucket, "status": status, "updated_at": updated_at, **counts}


def _entry(*works, status="Running", thread_id=1):
    return {"thread_id": thread_id, "status": status, "updated_at": "t0", "work": list(works)}


def _get(bucket=IMAGES, user=OWNER):
    return client(user).get(f"/umrs/buckets/{bucket}/status")


def _register(pipeline, bucket, count, status, skipped=0, ident=None):
    pipeline.threads.update_thread_dict(
        pipeline.cfg,
        {bucket: count},
        KEY,
        thread_ident=ident or f"job-{bucket}-{status}",
        work_status=status,
    )
    if skipped:
        with pipeline.threads.lock:
            entry = pipeline.threads.thread_dict[ident]
            entry["work"][0]["nb_skipped_indexed"] = skipped
            pipeline.threads.thread_dict[ident] = entry
        pipeline.threads.record_status_for_users_by_key([OWNER], KEY)


# -- the rule ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("works", "status"),
    [
        ([("Done", "t1"), ("Queued", "t2")], "Queued"),
        ([("Queued", "t9"), ("Pending", "t1")], "Pending"),
        ([("Pending", "t9"), ("Running", "t1")], "Running"),
        ([("Error", "t1"), ("Done", "t2")], "Done"),
        ([("Done", "t1"), ("Error", "t2")], "Error"),
    ],
)
def test_active_work_first_else_the_work_finished_last(works, status):
    entries = [_entry(_work(*work)) for work in works]
    assert buckets_api.pipeline_status(entries, IMAGES, 3)["status"] == status


def test_counts_cover_unfinished_work_only():
    entries = [
        _entry(_work("Done", "t1", nb_objects=100, nb_skipped_indexed=50)),
        _entry(_work("Running", "t2", nb_objects=10, nb_skipped_indexed=2)),
        _entry(_work("Queued", "t3", nb_objects=6, nb_skipped_indexed=1)),
        _entry(_work("Queued", "t3", bucket=TEXTS, nb_objects=1000)),
        _entry(_work("Pending", "t3", nb_objects="N/A")),
    ]
    assert buckets_api.pipeline_status(entries, IMAGES, 3) == {
        "status": "Running",
        "updated_at": "t2",
        "status_source": "live",
        "objects_indexed": 3,
        "submitted": 16,
        "already_indexed": 3,
        "waiting": 5,
    }


def test_a_work_without_its_own_status_has_the_one_of_its_job():
    entries = [_entry({"bucket": IMAGES, "nb_objects": 2}, status="Done")]
    result = buckets_api.pipeline_status(entries, IMAGES, 2)
    assert (result["status"], result["updated_at"]) == ("Done", "t0")


# -- the route -----------------------------------------------------------------


def test_owner_sees_queued_work_with_counts(pipeline):
    _register(pipeline, IMAGES, 5, ThreadStatus.QUEUED, skipped=2, ident="q1")
    response = _get()
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.pop("updated_at")
    assert body == {
        "bucket": IMAGES,
        "pipeline_configured": True,
        "settings_source": "config_file",
        "modality": "image",
        "model": "clip",
        "registered_model": None,
        "status": "Queued",
        "status_source": "live",
        "objects_indexed": 7,
        "submitted": 5,
        "already_indexed": 2,
        "waiting": 3,
        "failed": None,
    }


def test_work_of_another_bucket_says_nothing_about_this_one(pipeline):
    """The first job of a user replaces the startup rows of all their buckets."""
    reconcile_status_on_startup(pipeline.threads, pipeline.cfg)
    _register(pipeline, TEXTS, 1, ThreadStatus.RUNNING)
    images, texts = _get(IMAGES).json(), _get(TEXTS).json()
    assert (images["status"], images["status_source"]) == ("Done", "table_count")
    assert (texts["status"], texts["status_source"]) == ("Running", "live")


def test_startup_rows_are_a_table_count_not_live_work(pipeline):
    reconcile_status_on_startup(pipeline.threads, pipeline.cfg)
    for bucket, status in ((IMAGES, "Done"), (TEXTS, "Idle")):
        body = _get(bucket).json()
        assert (body["status"], body["status_source"]) == (status, "table_count")
        assert (body["submitted"], body["waiting"], body["updated_at"]) == (0, 0, None)


def test_another_users_bucket_reads_like_an_unknown_one(pipeline):
    foreign = _get(IMAGES, user="bob")
    unknown = _get("bob.xp.nothing", user="bob")
    assert foreign.status_code == unknown.status_code == 404
    assert foreign.headers[CODE] == unknown.headers[CODE] == "files.not_found"
    assert foreign.json()["detail"].replace(IMAGES, "B") == unknown.json()["detail"].replace(
        "bob.xp.nothing", "B"
    )


@pytest.mark.parametrize("bucket", ["alice.proj.made-by-api", f"{IMAGES}-output"])
def test_a_bucket_without_pipeline_settings_says_so(pipeline, bucket):
    pipeline.personal.owners["alice.proj.made-by-api"] = OWNER
    response = _get(bucket)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.pop("bucket") == bucket
    assert body.pop("pipeline_configured") is False
    assert set(body.values()) == {None}


def test_a_server_without_a_pipeline_answers_503(pipeline, monkeypatch):
    monkeypatch.setattr(buckets_api, "_pipeline_ctx", None)
    response = _get()
    assert response.status_code == 503
    assert response.headers[CODE] == "files.pipeline_unavailable"


@pytest.mark.parametrize("mode", ["mvp", "strict"])
def test_a_call_without_identity_is_refused(pipeline, monkeypatch, mode):
    monkeypatch.setenv("UMRS_AUTH_MODE", mode)
    assert _get(user=None).status_code == 401


def test_the_server_publishes_its_pipeline_without_the_control_socket(monkeypatch):
    import server_umrs

    monkeypatch.setattr(buckets_api, "_pipeline_ctx", None)
    server_umrs._publish_pipeline_to_http("tasks", "cfg", "cpu", "backend", "conf.json")
    ctx = buckets_api._pipeline_ctx
    assert (ctx.task_manager, ctx.server_cfg, ctx.control_mq) == ("tasks", "cfg", None)
