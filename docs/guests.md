# Guest workspaces (`apps.guests`)

Owner of guest work for SPEC-THEOREM-IMMERSIVE-PUBLICATION-FOUNDATION-1.0, WP5
(GUEST-01..06). The spec, requirements and evidence live in Theorem-UI under
`docs/plans/immersive-publication-foundation/`.

## Decisions this rests on (Travis, 2026-12-08)

| Decision            | Value                                                                                       |
| ------------------- | ------------------------------------------------------------------------------------------- |
| Owner               | Django-Theorem holds guest workspaces, budgets and the claim journal                         |
| Isolation           | One dedicated guest tenant in Postgres; each guest is a project in it, never its own tenant |
| Funding             | Guest model use is paid by the existing OpenRouter key                                       |
| Budget              | $10 per guest                                                                                |
| Spend after sign-up | Guest spend never counts against the account's own limit                                     |

No other limit has an approved value, so none is assumed (see Configuration).

## Lifecycle

```
visitor's first deliberate action
  UI server → POST /internal/guest/workspaces          → workspace + credential (once)
  UI server sets the credential in a host-only HttpOnly cookie (not built yet)

each run (Rust, before dispatch)
  POST /internal/guest/reservations {workspaceId, epoch, runKey}   hold $GUEST_RUN_HOLD_USD
  POST /internal/guest/reservations/{id}/settle {costMicros}      or /release

"keep what you started"
  UI server → POST /internal/guest/claims/continuations {credential} → single-use ticket
  ticket kept in the UI server's own sign-in state (never a URL); visitor signs in
  UI server → POST /internal/guest/claims {continuation, credential, workosUserId, tenantSlug}
  workspace is frozen (no new runs); in-flight runs settle or are released
  store copy into the account's tenant (not built yet), then
  POST /internal/guest/claims/{id}/complete {mapping, receipt} → credential revoked, epoch bumped
  or POST /internal/guest/claims/{id}/abandon → the visitor keeps working as a guest

expiry (Celery beat, every GUEST_EXPIRY_SWEEP_INTERVAL_SECONDS)
  active workspaces past TTL: credential revoked, holds released, state expired
  GET /internal/guest/purges → the store purges each one → POST /internal/guest/purges/{id}
```

## Rules the owner enforces

- **Caller.** Every route needs a machine key minted for the guest tenant with
  `guest:admit`. A key for any other tenant, even with `*`, is refused (403).
- **Off by default, fail closed.** `GUEST_ENABLED` is false by default. With it on,
  any missing or invalid limit answers `503 guest_policy_incomplete` and lists the
  missing settings. A hold of zero or above the budget is invalid.
- **Credentials.** Visitor credentials (`thg_…`) and claim tickets (`thc_…`) are 32
  random bytes. Only SHA-256 digests are stored; plaintext is returned once and
  never logged. Every unusable credential (unknown, expired, revoked, claimed,
  malformed) gets the same `401 guest_credential_invalid`.
- **Budget.** A run holds `GUEST_RUN_HOLD_USD` before it dispatches. The hold is
  refused if spent + held + hold would pass the guest's budget (`402`), the
  guest already has `GUEST_MAX_CONCURRENT_RUNS` holds (`429`), or every guest's
  spend today would pass `GUEST_GLOBAL_DAILY_USD` (`503`). The workspace row is
  locked first and the day's ledger second, so concurrent reservations never
  overspend. `runKey` makes a retried admission return its first reservation.
  A run that costs more than its hold is recorded at its real cost, and the
  next hold sees it.
- **Budget is fixed at start.** A later change to `GUEST_BUDGET_USD` does not
  change a workspace already started.
- **Spend stays with the guest.** Guest spend is kept on the workspace and the
  daily ledger only. Nothing writes it to any tenant's `credit_usd_micros`, so a
  claim never touches the account's allowance.
- **Claim.** One claim per workspace (one-to-one). The ticket is single-use and
  short-lived, bound to the workspace's epoch, and is redeemed together with the
  visitor's credential and an account the caller asserts from its own validated
  sign-in. The account must be an active member of an active tenant other than
  the guest tenant. The rightful account replaying gets the same claim (`200`);
  any other account gets `409 guest_claim_taken`. Completion is refused while a
  run still holds money, needs a non-empty one-to-one id mapping, and revokes
  the credential.
- **Expiry.** A workspace mid-claim is not expired; its claim completes or is
  abandoned first.

## Configuration

| Setting                            | Default | Meaning                                                                           |
| ---------------------------------- | ------- | --------------------------------------------------------------------------------- |
| `GUEST_ENABLED`                    | off     | Master switch                                                                     |
| `GUEST_TENANT_SLUG`                | none    | The dedicated guest tenant                                                        |
| `GUEST_BUDGET_USD`                 | `10`    | Per-guest budget (approved)                                                       |
| `GUEST_RUN_HOLD_USD`               | none    | Held per run before dispatch; the Rust run must be bounded to it (max tokens)     |
| `GUEST_GLOBAL_DAILY_USD`           | none    | Every guest's spend per UTC day                                                   |
| `GUEST_MAX_CONCURRENT_RUNS`        | none    | Runs one guest may have in flight                                                 |
| `GUEST_TTL_HOURS`                  | none    | Hours from start until an unclaimed workspace expires (fixed, not sliding)       |
| `GUEST_MAX_NEW_WORKSPACES_PER_DAY` | none    | New guest workspaces per UTC day                                                  |
| `GUEST_CLAIM_CONTINUATION_SECONDS` | none    | Lifetime of a claim ticket                                                        |
| `GUEST_EXPIRY_SWEEP_INTERVAL_SECONDS` | 900  | How often the expiry sweep runs                                                   |

Setup: `manage.py create_guest_tenant <slug> --mint-key` (prints the key once),
then `manage.py provision_tenant_store <slug>` for its store, then the settings.

## Not built yet

- The UI server's cookie and the visitor-facing routes (Theorem-UI).
- Rust calling `reservations` before each guest run and `settle` after it, and
  the guest principal that scopes a run to its workspace project (Theorem).
- The store-level copy of a claimed workspace into the account's tenant, which
  produces the `mapping`, and the store purge of expired workspaces (Theorem).
- The privacy notice shown before the first submit (wording not yet approved).

## Tests

`tests/test_guests.py`. The four concurrency tests need Postgres:

```bash
DATABASE_URL=postgres://<user>@<host>:<port>/<db> pytest -q tests/test_guests.py
```
