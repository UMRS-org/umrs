# UMRS Configuration Examples

This directory contains example JSON configuration files for UMRS server and
user setups. These files are references and starting points; they are **not**
deployed automatically.

The older `deploy_cfg.sh` helper is no longer part of the current branch.
Today, an operator can adapt these examples into an external site directory and
use the shared setup implementation through that site's shim, or copy them
manually into `~/.config/umrs/`.

## Typical Target Layout

```text
~/.config/umrs/
  conf_umrs.json
  users/
    user1.json
    user2.json
  tmp/
```

## What These Examples Cover

- `conf_umrs*.json` files show server-side configuration patterns.
- Server configs can declare `user_files_dir`; uploaded/reloaded user JSONs are
  stored there instead of relying on an implicit default next to the server.
- `umrs/users/*.json` files show per-user experiences, bucket aliases,
  modality configuration, and model settings.
- The examples include both general-purpose users and more specialized
  tomography/HMAE-oriented configurations.

## Recommended Usage

### Manual copy

Copy the example files you want to adapt into your config directory and edit
them there:

```bash
mkdir -p ~/.config/umrs/users
cp src/umrs_cfg_example/umrs/conf_umrs.json ~/.config/umrs/conf_umrs.json
cp src/umrs_cfg_example/umrs/users/user1.json ~/.config/umrs/users/user1.json
```

The example `conf_umrs.json` already sets `"user_files_dir": "~/.config/umrs/users"`
so server-side FILE uploads and reloads keep using the same canonical user
config directory.

### Site setup scripts

For real deployments, use an operator-owned site directory and its setup shims.
The generic shared implementation is under `deploy/_common/`; real endpoint,
wrapper, tunnel and site values stay outside this code repository.

## See Also

- [../../doc/umrs_overview.md](../../doc/umrs_overview.md)
- [../../doc/multi_users.md](../../doc/multi_users.md)
- [../../deploy/_common/README.md](../../deploy/_common/README.md)
- [../../deploy/templates/README.md](../../deploy/templates/README.md)

