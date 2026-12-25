# Login issuer: guide for operators

The login issuer gives one login for every HPC site of an institution
(ADR-137). It is a small service of its own, `umrs-issuer`. A stand-alone
installation does not need it.

1. The person logs in once, at the institution's identity provider.
2. The issuer checks the provider's signed answer, finds the person's UMRS
   account and returns a **login grant**. The client keeps the grant and sends
   it to the issuer only, never to a site.
3. For each site, the client exchanges the grant for a **site token**. It is
   valid at that site only, for at most an hour.

Each site has its own signing key. The issuer holds the private keys; a site
holds its public key and checks tokens without asking the issuer. When the
issuer is down, tokens already issued work until they expire, and new logins
and exchanges wait.

## What is enforced

- The issuer decides by the user record of the site the token is for, read at
  every exchange. Without an enabled record there is no token. The token says
  `admin` only when that record does.
- A login needs an ID token of the configured provider, made for the configured
  client, carrying the nonce the issuer gave out for this login. A login can be
  completed once, within ten minutes.
- The answer of a login in the browser names this issuer's own address. A client
  that began its login at another address does not hand on the code.
- Where security keys are accepted, a login with one needs the key's touch and
  its PIN, confirmed under the key's own signature.
- An identity that no record names, that two accounts share, or whose records
  are disabled is refused by name. Nobody gets an account or a project by
  logging in.
- The database holds SHA-256 hashes of grants, nonces and used tokens. Audit
  rows and logs hold none of them, and no token, code or signature.
- A web console gets a site token only for a code that is good once, for about a
  minute, for one site, its one configured address and the browser that began
  the login. No address comes from the request, and no token is in an address.
- Service tokens and the revocation of a person's logins are commands of the
  operator. No HTTP route offers them.

## Set it up

Run the issuer as its own system user. It needs no container socket, no SSH
key and no environment file of a site server.

1. **Migrate the database** with `umrs-server admin migrate`. Migrations
   0162, 0163 and 0166 add the issuer's tables.

2. **Create a database role** that can do only what the issuer needs:

   ```sql
   CREATE ROLE umrs_issuer LOGIN PASSWORD '...';
   GRANT SELECT (venue, username, email, role, disabled, projects, oidc_subject) ON users TO umrs_issuer;
   GRANT SELECT, INSERT, DELETE ON login_starts TO umrs_issuer;
   GRANT SELECT, INSERT, UPDATE, DELETE ON login_grants TO umrs_issuer;
   GRANT SELECT, INSERT ON login_used_tokens TO umrs_issuer;
   GRANT INSERT, SELECT (event_id) ON audit_events TO umrs_issuer;
   ```

   The issuer does not start when a table or one of these rights is missing,
   and names it. Security keys and web consoles need one more each; see
   below.

3. **Create one key per site**, as the issuer's user:

   ```bash
   umrs-issuer new-key --site site-a --out /etc/umrs-issuer/keys/site-a.key
   ```

   The file has mode 0600 and must stay the issuer's own. The issuer does not
   start with a key file that others can read, or with one key for two sites.

4. **Write the configuration file** and check it. It has to belong to root or
   to the issuer's user, and nobody else may be able to change it: it names the
   provider whose word is believed.

   ```bash
   export UMRS_ISSUER_CONFIG=/etc/umrs-issuer/issuer.json
   umrs-issuer check
   ```

5. **Give each site its public key.** The site's server and gateway read it
   through `JWT_SITE_KEYS_FILE`, together with `JWT_SITE_NAME` (the site's name
   below) and `JWT_SITE_ISSUER` (`issuer` below):

   ```bash
   umrs-issuer public-keys --site site-a --out /srv/public-keys/site-a/keys.json
   ```

   `JWT_SITE_MAX_TTL_SEC` is the longest lifetime they accept, in seconds
   (default 2678400, 31 days): a whole number above 0 of at most ten digits.
   The site's server does not start with another value.

   The command replaces the file as a whole. Mount its directory into a
   container, not the file, or the container keeps seeing the old one.

6. **Start it** with `umrs-issuer serve`. It listens on `UMRS_ISSUER_HOST`
   (default `127.0.0.1`), port `UMRS_ISSUER_PORT` (default 8020), and finds the
   database by `DATABASE_URL` or the `DB_*` variables. The front end's web
   server ends TLS and passes one path of the login origin to it, without that
   prefix. Route the path straight to the issuer, not through a site's gateway.
   Run one process: the request limits are counted in its memory.

   Set a time limit for request headers and bodies at that web server, and let
   nothing else reach the issuer's port. The issuer itself waits ten seconds for
   a body and serves 20 requests of one address at once. Beyond 200 connections
   in all it answers a plain 503.

A missing, wrong or unknown setting stops the start with exit code 78, and the
message names it.

## The configuration file

```json
{
  "issuer": "https://login.example.org/umrs",
  "sites": {
    "site-a": {
      "key_file": "/etc/umrs-issuer/keys/site-a.key",
      "label": "Site A",
      "path": "/site-a"
    }
  },
  "provider": {
    "issuer": "https://idp.example.org",
    "client_id": "...",
    "authorize_url": "https://idp.example.org/authorize",
    "token_url": "https://idp.example.org/token",
    "keys_url": "https://idp.example.org/keys",
    "redirect_uri": "https://login.example.org/umrs/callback",
    "client_callback": "http://127.0.0.1:18338/callback",
    "accepted_acr": ["..."]
  },
  "second_factor": {"admins": "report", "everyone": "off"},
  "old_tokens": "off",
  "security_keys": "off",
  "trusted_proxies": ["127.0.0.1"]
}
```

| Setting | Meaning |
|---|---|
| `issuer` | The `iss` of every site token. Required. |
| `sites.<name>` | `<name>` is the `name` in the site's `site.yaml`, under which its user records are stored. `key_file` is required; `other_key_file` is a second key to publish during a rotation; `label` and `path` are shown to clients. `console_callback`: see "Web consoles". |
| `provider` | An OpenID Connect provider that knows the issuer as a public client with PKCE. Leave it out only while `old_tokens` or `security_keys` is `accept`. |
| `provider.redirect_uri` | The one address registered at the provider: `https://<host><login path>/callback`. With `client_callback` the issuer does not start with another form, because its answers name this address without `/callback`. r4 needs this form, and the host has to be the one of the gateways' addresses. A local address is only for another kind of client that the provider calls itself. |
| `provider.client_callback` | Where `/callback` sends the browser on: the client on the person's own machine. r4 needs it. |
| `provider.subject_claim` | The claim that holds the `oidc_subject` of the user records. Default `sub`. Choose only a claim that people cannot change and that is never given to somebody else. |
| `provider.max_login_age_sec` | How long ago the person may have logged in at the provider. Default 3600, at most 86400. |
| `provider.accepted_acr`, `provider.accepted_amr` | The values that prove a second factor; see below. |
| `provider.requested_acr` | The `acr_values` to ask the provider for. Default: `accepted_acr`. |
| `second_factor.admins`, `second_factor.everyone` | `off` (default), `report` or `enforce`. `everyone` includes administrators. |
| `old_tokens` | `off` (default) or `accept`; see below. |
| `security_keys` | `off` (default) or `accept`; see "Security keys". `issuer` has to be ASCII without blanks then. |
| `trusted_proxies` | Addresses whose `X-Forwarded-For` is believed. Name the web server in front, or all clients share one request limit. |
| `lifetimes` | `site_token_sec` (3600), `grant_sec` (604800), `admin_sec` (28800), `service_token_days` (30), `login_sec` (600). A file can shorten them, not lengthen them. |
| `limits` | Requests per minute: `logins_per_address` (30), `logins_per_user` (10), `exchanges_per_address` (240), `exchanges_per_user` (60), `redemptions_per_address` (6000). `/callback` and `/console` are each counted apart, with the number of `logins_per_address`. `redemptions_per_address` is for `/console-token` alone: all requests of a site's gateway come from its one address, those with a made-up code too. |

## Whose login it is

The provider's subject has to be the `oidc_subject` of the person's records.
Set it at every site where the person has an account:

```bash
umrs-server admin user set-oidc-subject alice 0123456    # without a subject: unlink
```

The issuer reads the user records from the database, not from the files in the
site's `user_files`. Run every `admin user` command where it finds the site's
`site.yaml` and database settings, for example with
`umrs-server admin --deploy-dir <the site's directory> user ...`. Without them,
or with `UMRS_ADMIN_CLI_DB=off`, a link, an unlink, a role or a disable does not
reach the site's records in the database, and the command does not always say
so. The issuer then goes on with the old record until the site's server starts
again. The same holds when the command prints
`warning: users row not updated`: correct the cause and run it again. After
that warning `enable`, `set-role`, `set-oidc-subject`, `disable`, `delete` and
`remove-from-project` end with 1, so that a script sees it. When another record
of the site holds the login subject, running the command again does not help:
the command says so. Take the subject from that record, or unlink this one with
`umrs-server admin user set-oidc-subject <name>`.

**Deleting an account** (`user delete alice --purge`) removes its file only when
the database record is disabled and unlinked. If that record cannot be written,
the command keeps the file, says so and ends with 1: correct the cause and run
it again. Where the user files are the authority (the default), the file keeps
the login subject until it is removed, so that the account stays closed for the
person's provider tokens too. With `--deprovision`
the command stops there before it removes any storage or database. Where it
finds no database settings or no site name, it cannot reach that record. It then
deletes the file with a warning, and a later start of the server does not change
the record. To close it, add the account again where both are found and delete
it there. `umrs-issuer revoke` alone does not help: the person can log in again.

**Give every record a project** (`umrs-server admin user add-to-project alice
<project>`) before you move people over, or set `JWT_DEFAULT_PROJECT` at the
site's gateway. A site token names the projects of the record and no others.
With an empty list the account is `enabled` and gets its token, but a gateway
without a default project refuses it with 401 `Token missing project_id claim`.
A project that an older token got on the command line does not count.

A login opens only the records that name its subject. The same username at
another site can be somebody else, so a record there without the link is not
opened (`login.identity_ambiguous`), and `/sites` shows it as `not_linked`.
Removing or changing the link of a record ends what earlier logins get there.

A subject that equals a username is accepted for that account only when none
of its records names another subject. Records of one username that name
different subjects are refused (`login.identity_ambiguous`). The audit row of a
refused login holds the subject, so an administrator can link it. A subject is
stored as `<redacted>` when it has other characters than ASCII letters, digits
and `._:@+/-` (for example `|`), is longer than 96 characters, starts like a
secret (for example `sk-`) or contains an IP address. Take it from the
provider's user administration then.

## Second factor

The issuer asks the provider for a second factor and checks the signed answer.
A login counts as proven when the ID token's `acr` is one of `accepted_acr`.
Only when the token has no `acr`, one of its `amr` values must be in
`accepted_amr`. List only values that mean two factors by themselves.

With `accepted_amr` alone nothing is asked for, and only a provider that asks
by itself lets people pass. Set `requested_acr` for the others.
`umrs-issuer check` and the start warn about this.

With `report`, logins without it pass and their audit rows say `missing`.
With `enforce` they are refused (`login.second_factor_required`), and so are
exchanges of older grants without it. `admins` covers everybody whose record is
an administrator's at one of the sites. An older platform token is no proof of
a second factor.

An administrator's rights last eight hours from the login at the provider.
After that the grant still gives tokens, without the admin role, until the
person logs in again.

## Security keys

A person can log in with a FIDO2 security key and its PIN, without the
provider. Such a login has a proven second factor. Give the issuer's role its
right first, then set `security_keys` to `accept` and restart:

```sql
GRANT SELECT, INSERT, UPDATE ON login_keys TO umrs_issuer;
```

If the provider cannot prove a second factor, `second_factor` can be used
without `accepted_acr` and `accepted_amr`: then only security keys prove one.

**Make a key** on the person's machine, with OpenSSH 8.4 or newer:

```bash
ssh-keygen -t ed25519-sk -O verify-required -f ~/.ssh/id_umrs_login    # or ecdsa-sk
```

Only the types `sk-ssh-ed25519@openssh.com` and
`sk-ecdsa-sha2-nistp256@openssh.com` are accepted. A plain SSH key is refused,
also one with a passphrase, because the server cannot see that the passphrase
was used. Use a key of its own for this, not the one that signs jobs.

**Add it to the account** in one of two ways:

- The person adds it with a login whose second factor was proven at most 15
  minutes ago. The time counts from the login at the provider, so somebody who
  is still logged in there may have to log out there first. This does not
  depend on `second_factor`: from then on the key itself counts as one. The new
  key signs too, with its PIN.
- An administrator adds it, for somebody who has no such login. The command
  believes the administrator about whose key it is, and that it was made on a
  security key: take the file from the person directly.

  ```bash
  umrs-issuer add-key --user alice --public-key id_umrs_login.pub
  umrs-issuer keys --user alice
  umrs-issuer remove-key --user alice --fingerprint SHA256:...    # or --all
  ```

An account has at most five keys, and a key belongs to one account. It opens
what the login that added it would open: after a change of the record's link the
key has to be added again.

A key that an administrator adds belongs to the subject that the records of the
username name. The command refuses (`login.identity_ambiguous`) when only some
of them name one, because the others can be somebody else's: link or unlink them
first. A subject that equals the username counts as the same person. Where no
record names a subject, the key opens every record of the username, until one of
them is linked to another subject; then it has to be added again. Logins made
with it before the link go on; end them with `umrs-issuer revoke`. The command
prints the sites where the key opens the account: check that they are all the
same person's.

**Removing a key** takes the same proof as adding one: the person needs a login
whose second factor was proven at most 15 minutes ago, or an administrator does
it. It ends every login that was made with a security key of that account, also
those with another key.

**After the loss of a key**, look at the list of the account's keys too. A login
with the lost key can have added others, and they stay when only the lost one is
removed. If you do not know every key in the list, use
`umrs-issuer remove-key --user alice --all` and add the good ones again.

**When no enabled record** of the person is left at any site, the issuer removes
the keys within 30 seconds, for good: add them again after enabling the account.
It does so with `security_keys: off` too, as long as its role keeps the right on
`login_keys`. If you take the right away, or while the issuer does not run,
remove the keys of closed accounts with `remove-key --all` before keys are
accepted again. Before you give a username to another person, remove its keys.

Setting `security_keys` to `off` does not end the logins that were made with a
key: use `umrs-issuer revoke`.

**What is signed.** The client asks for a challenge, which is good for one try
within five minutes and does not depend on who asks. It writes this text, each
line ended by one line feed, and signs it with
`ssh-keygen -Y sign -n umrs-login-v1`:

```
UMRS login
issuer: https://login.example.org/umrs
challenge: <the challenge>
```

To add a key the text is:

```
UMRS security key enrolment
issuer: https://login.example.org/umrs
account: <the username that /key-add-start named>
challenge: <the challenge>
```

The client must take `issuer` from its own settings, not from the answer of the
server it talks to, and compare it with `/info`. A signature that another
server asked for is then refused here. It sends the signature file without its
first and last line, as one line of base64.

The issuer refuses a signature with another namespace, text or key, one without
the flags for touch and PIN, and one with bytes left over. The key's counter
has to rise with each login, except for keys that always send 0. A counter that
does not rise can mean a copy of the key: the audit row says `counter` and names
the account.

## Web consoles

The web console of a site can log in here instead of asking for a token. Give
the issuer's role its right first:

```sql
GRANT SELECT, INSERT, DELETE ON login_console_codes TO umrs_issuer;
```

Then name the site's one address in `issuer.json` and restart:

```json
"site-a": {
  "key_file": "/etc/umrs-issuer/keys/site-a.key",
  "console_callback": "https://site-a.example.org/auth/web-login/callback"
}
```

It is an https address without a query, at the root of the console's host. The
host is a name of letters, digits, dots and hyphens, not an address of numbers. It
must be, letter by letter, the one in the settings of that site's gateway.

**A console needs a host name that serves this one site and nothing else.** A
browser lets every page of a host read the addresses of the host's other pages,
and the address of the way back holds the code. Cookies, too, go to every site of
a host. So with more than one site the issuer does not start when a console has the host of another console or of
`provider.redirect_uri`. It cannot see what else a host serves: that is for you
to check. Two ports of one name are one host here, as they are for cookies.

A console login goes through the provider,
so `provider.redirect_uri` has to be this issuer's own
`https://<login path>/callback`. `client_callback` is not used for it.
The web server in front has to pass the cookie `__Secure-umrs-console-login` on
to `/callback`. The issuer reads no other cookie, so remove the rest there. Keep
the query of `/callback` and of `console_callback` out of every log and trace:
it holds a code. Look also at the lines of requests that a web server answers
itself (a limit, a backend that is down): those codes are not used up.

1. The gateway sends the browser to `/console` with the site's name, a `state`
   and a PKCE challenge (S256). The secret behind both stays in a cookie of that
   browser.
2. The issuer keeps the login in a cookie for its `/callback` only (`Secure`,
   `HttpOnly`, `SameSite=Lax`) and sends the browser to the provider. The second
   factor is asked for and checked as in every login.
3. The browser goes back to `console_callback` with `code` and `state`, or with
   `error` and `state`. `error` is a code of the table below without `login.`.
4. The gateway sends the code and the verifier to `/console-token` and gets the
   site token. The first request that names a code uses it up, whether or not it
   is refused.

The token lasts as every site token does, at most an hour, and the console's
session ends with it. The person then logs in again; the provider may still
remember them. `umrs-issuer revoke` also ends codes that are not used yet.

## Older platform tokens

With `old_tokens: accept` and the deployment's `JWT_SECRET` in its environment,
the issuer takes a valid token of `umrs-server admin token generate-jwt` as
proof of login, once per token. The grant ends no later than that token would
have. Roles and projects come from the user records, not from the token. Use it
to move people over, then set it to `off` and remove the secret.

Such a token proves a username. It opens the records of that name at every
site, linked or not, as long as they do not name different subjects. Before you
give a username to another person, end its logins (see below).

## Service tokens

A program that cannot log in gets a token for one site:

```bash
umrs-issuer service-token --site site-a --user svc-example --days 30 --out /run/svc/token
```

The account must exist at that site and be enabled. More than 30 days are
refused. An administrator's record gives an ordinary token unless `--admin` is
given. `--out -` writes the token to standard output. A service token cannot be
withdrawn one by one: disable the account, or replace the site's key.

## End a login

- The client logs out.
- `umrs-issuer revoke --user alice` ends every login of a person. Their security
  keys stay; remove them with `umrs-issuer remove-key`.
- `umrs-server admin user disable alice` at a site ends new tokens for that
  site at once. When no enabled record is left at any site, the issuer ends the
  person's grants within 30 seconds, for good: enabling the account later does
  not bring them back.

Site tokens that are already out end by their own expiry; the site's own check
of the account applies until then.

## Replace a site's key

1. Create the new key and name it as `other_key_file`; restart the issuer.
2. Write the site's public key file again. It now holds both keys. Its servers
   read it when the first token with the new key arrives.
3. Swap `key_file` and `other_key_file`; restart the issuer.
4. When the last token of the old key has ended (an hour, or up to 30 days with
   service tokens), remove `other_key_file` and write the public file again.

If a key was disclosed, do steps 1 to 4 at once and restart the site's servers
and gateway, so that they drop the old key.

## HTTP routes

Requests are `POST` with a JSON object of at most 16 KiB; answers are JSON.

| Route | Sends | Gets |
|---|---|---|
| `GET /info` | | `issuer`, `login_methods` (`provider`, `old_token`, `security_key`) |
| `/start` | `{}` | `login` (secret, for the client only), `state`, `authorize_url`, `expires_in` |
| `GET /callback` | the provider's answer | a redirect to `client_callback` with `code`, `state` and `iss`, or `error`, `state` and `iss`; for a console login, to its `console_callback` |
| `/complete` | `login`, `state`, `code` | `grant`, `username`, `second_factor`, `expires_at` |
| `/old-token` | `token` | as `/complete` |
| `/key-start` | `{}` | `challenge`, `expires_in` |
| `/key-complete` | `challenge`, `signature` | as `/complete` |
| `/key-add-start` | `grant` | `username`, `challenge`, `expires_in` |
| `/key-add` | `grant`, `challenge`, `signature` | `fingerprint` |
| `/keys` | `grant` | `keys`: `fingerprint`, `added_by` (`person`, `operator`), `added_at`, `last_used_at` (or null) of every key |
| `/key-remove` | `grant`, `fingerprint` | `logins_ended`, a number |
| `/sites` | `grant` | `sites`: `name`, `label`, `path` and `account` of every site. `account` is `enabled`, `disabled`, `absent` or `not_linked`; only `enabled` gives a token |
| `/site-token` | `grant`, `site` | `token`, `site`, `username`, `roles`, `expires_at` |
| `/logout` | `grant` | `ended` |
| `GET /console` | `site`, `state` (32 to 128 letters, digits, `_`, `-`), `code_challenge` | a redirect to the provider |
| `/console-token` | `site`, `callback`, `code`, `verifier` | as `/site-token` |
| `GET /health` | | `status` |

A client opens `authorize_url` in the browser and must compare the `state` that
comes back with its own before it calls `/complete`.

It must also compare `iss`, after the model of RFC 9207. `iss` is the address of
this issuer as clients know it: `provider.redirect_uri` without `/callback`. The
client calls `/complete` only when exactly one `iss` came and it is the address
where it called `/start`. Otherwise another service passed its login on to this
issuer, and the code must go to nobody. There is no setting that leaves `iss`
out, and the issuer does not pass on one that a request brings.

A refusal has the header `x-platform-error-code` and the same word as
`error_id`:

| Code | Status | What to do |
|---|---|---|
| `login.not_started`, `login.provider_refused`, `login.id_token_refused` | 401 | start the login again |
| `login.old_token_refused`, `login.old_token_used` | 401, 409 | log in at the provider |
| `login.grant_unknown`, `login.grant_expired`, `login.grant_revoked` | 401 | log in again |
| `login.second_factor_required` | 403 | log in with a second factor |
| `login.key_refused` | 401 | start the login again; the message says what the signature lacks |
| `login.key_unknown` | 404 | add the key, or use another one |
| `login.key_known`, `login.key_limit` | 409 | use the key, or remove one |
| `login.login_too_old` | 403 | log in again, at the provider too, then add or remove the key |
| `login.identity_unknown`, `login.identity_ambiguous`, `login.account_disabled`, `login.account_absent` | 403 | ask an administrator |
| `login.method_off` | 403 | use a way named by `/info` |
| `login.site_unknown` | 404 | use a site named by `/sites` |
| `login.bad_request`, `login.too_large` | 400, 413 | correct the request |
| `login.rate_limited` | 429 | wait for `Retry-After` seconds |
| `login.provider_unavailable`, `login.unavailable` | 503 | try again; the grant is still good |
| `login.failure` | 500 | read the issuer's log |

## Audit rows

`login.granted`, `login.refused`, `login.site_token`, `login.service_token`,
`login.revoked`, `login.key_added` and `login.key_removed` in `audit_events`. A
security key is named by its fingerprint. A site token's row and the token share the
`jti`. Requests over a limit give one row per minute. Refusals that name no
person give at most ten rows a minute for one address. A row that cannot be
stored does not hold back the answer: the log has the row, and a warning.
