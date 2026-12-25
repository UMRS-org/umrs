import configparser
import stat

import pytest
from umrs.shared.storage import minio as minio_storage
from umrs.shared.storage.s3 import s3_strong_password


def test_s3_strong_password_never_starts_with_dash():
    for _ in range(64):
        secret = s3_strong_password()
        assert secret
        assert not secret.startswith("-")


def test_minio_create_user_with_policy_rejects_unsafe_leading_dash_secret():
    with pytest.raises(ValueError, match="must not start with '-'"):
        minio_storage.minio_create_user_with_policy(
            "user1",
            "-unsafe-secret",
            "myminio",
            "listonly",
        )


def test_minio_s3_create_user_rewrites_unsafe_existing_secret(tmp_path, monkeypatch):
    admin_cfg_path = tmp_path / "admin.s3cfg"
    user_cfg_path = tmp_path / "user1.s3cfg"

    admin_cfg_path.write_text(
        "[default]\n"
        "host_base = 127.0.0.1:9000\n"
        "bucket_location = us-east-1\n"
        "use_https = False\n"
        "check_ssl_certificate = False\n"
        "access_key = minioadmin\n"
        "secret_key = minioadmin\n"
        "alias = myminio\n",
        encoding="utf-8",
    )
    user_cfg_path.write_text(
        "[default]\n"
        "host_base = 127.0.0.1:9000\n"
        "bucket_location = us-east-1\n"
        "use_https = False\n"
        "check_ssl_certificate = False\n"
        "access_key = user1\n"
        "secret_key = -unsafe-secret\n"
        "alias = myminio\n",
        encoding="utf-8",
    )

    captured = {}

    monkeypatch.setattr(minio_storage, "minio_check_create_alias", lambda *args, **kwargs: True)
    monkeypatch.setattr(
        minio_storage, "minio_check_create_list_only_policy", lambda alias: "listonly"
    )
    monkeypatch.setattr(
        minio_storage,
        "minio_check_create_user_list_policy",
        lambda alias, username: f"list-{username}",
    )
    monkeypatch.setattr(
        "umrs.shared.storage.s3.s3_strong_password",
        lambda length=24: "safeSecret123",
    )

    def fake_create_user(user, password, target, policy_name):
        captured["user"] = user
        captured["password"] = password
        captured["target"] = target
        captured["policy_name"] = policy_name

    monkeypatch.setattr(minio_storage, "minio_create_user_with_policy", fake_create_user)

    alias, s3cfg_content = minio_storage.minio_s3_create_user(
        "user1",
        s3_connection=None,
        user_s3_configuration_file=str(user_cfg_path),
        admin_s3_configuration_file=str(admin_cfg_path),
    )

    assert alias == "myminio"
    assert s3cfg_content is not None
    assert captured == {
        "user": "user1",
        "password": "safeSecret123",
        "target": "myminio",
        "policy_name": "list-user1",
    }

    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cfg.read(user_cfg_path)
    assert cfg.get("default", "secret_key") == "safeSecret123"


def test_s3_secrets_are_written_for_the_owner_only(tmp_path, monkeypatch):
    """The user's s3cfg and its mirror hold a secret key: mode 0600."""
    admin_cfg = tmp_path / "admin.s3cfg"
    admin_cfg.write_text("[default]\nhost_base = h:9000\naccess_key = a\nsecret_key = s\n")
    (tmp_path / "user_files").mkdir()
    monkeypatch.setenv("UMRS_CONFIG", str(tmp_path))
    for name in (
        "minio_check_create_alias",
        "minio_check_create_user_list_policy",
        "minio_create_user_with_policy",
    ):
        monkeypatch.setattr(minio_storage, name, lambda *_args, **_kwargs: "ok")
    target = tmp_path / "new" / "s3cfg_user1"

    minio_storage.minio_s3_create_user("user1", None, str(target), str(admin_cfg))

    mirror = tmp_path / "user_files" / "s3cfg_user1"
    assert [stat.S_IMODE(p.stat().st_mode) for p in (target, mirror)] == [0o600, 0o600]
    assert mirror.read_text() == target.read_text()
