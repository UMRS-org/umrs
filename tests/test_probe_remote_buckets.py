"""``bucket list`` probes S3: it counts the objects of the user's own buckets
only, not of every bucket its credentials can list (786 on a test machine,
52 s)."""

import sys
import types

import client_umrs


def test_probe_counts_only_the_buckets_of_the_user(tmp_path, monkeypatch):
    s3cfg = tmp_path / "s3cfg_user1_60"
    s3cfg.write_text("")
    names = [
        "user1-60.images-and-texts.bucket-3",
        "user1-60.extra",
        "user1-6.images-and-texts.bucket-3",  # another user, same start
        "user2.images-and-texts.bucket-1",
    ]

    class _S3:
        def list_buckets(self):
            return {"Buckets": [{"Name": n} for n in names]}

    monkeypatch.setitem(sys.modules, "boto3", types.SimpleNamespace(client=lambda *_a, **_k: _S3()))
    monkeypatch.setattr(client_umrs, "_read_s3cfg", lambda _path: {})
    monkeypatch.setattr(client_umrs, "_s3_endpoint_from_cfg", lambda _cfg: ("https://s3", False))
    counted = []

    def _stats(s3, bname):
        counted.append(bname)
        return 7, 0

    monkeypatch.setattr(client_umrs, "_bucket_object_stats", _stats)

    probe = client_umrs._probe_remote_buckets("user1_60", {"s3_configuration_file": str(s3cfg)})

    assert counted == ["user1-60.images-and-texts.bucket-3", "user1-60.extra"]
    assert probe["remote_names"] == {
        "user1-60.images-and-texts.bucket-3": 7,
        "user1-60.extra": 7,
    }
