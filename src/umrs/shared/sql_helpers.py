"""Client-safe helpers for UMRS database naming and SQL metadata shape."""

import re

#: Experience name of the database of an owner's API buckets
#: (``server/bucket_pipeline.py``). Its role is ``ub_<24 hex digits>``, computed
#: from the owner's name, which is no secret: no config file may use either.
API_BUCKETS_XP = "buckets"
_API_BUCKETS_ROLE = re.compile(r"ub_[0-9a-f]{24}", re.IGNORECASE)
_API_BUCKETS_DB = re.compile(rf"{API_BUCKETS_XP}_ub_[0-9a-f]{{24}}")


def is_api_buckets_db(db_name: str) -> bool:
    return _API_BUCKETS_DB.fullmatch(db_name) is not None


def reserved_for_api_buckets(sql_username: str, xp_name: str, username: str) -> bool:
    """Whether an experience of a config file names the SQL role or the
    database of somebody's API buckets."""
    return (
        _API_BUCKETS_ROLE.fullmatch(sql_username) is not None
        or is_api_buckets_db(create_db_name(sql_username, xp_name, username))
        or is_api_buckets_db(create_db_name(sql_username, xp_name))
    )


def create_db_name(sql_username, xp_name, username=None):
    """Build the per-experience Postgres database name.

    The platform ``username`` is appended so two different users that pick the
    same ``(xp_name, sql_username)`` pair get separate, isolated databases —
    mirroring how S3 buckets are already namespaced per user. ``username`` is
    optional: when omitted the legacy (un-namespaced) name is returned, which
    callers use to locate and migrate pre-existing databases.
    """
    db_name = xp_name + "_" + sql_username
    if username:
        db_name = db_name + "_" + username
    db_name = db_name.replace(" ", "_").lower()
    return db_name


def metadata_dict(sql_cfg):
    metadata = {}
    for i, column in enumerate(sql_cfg["meta_data"]):
        metadata[f"key{i}"] = column

    return metadata
