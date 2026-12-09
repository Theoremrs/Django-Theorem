"""Guest workspaces: policy, admission, budget, claim and expiry.

The concurrency tests at the end need Postgres (row locks); SQLite runs the
rest. Money is in micros: $10 is 10_000_000.
"""

from __future__ import annotations

import logging
import threading
import uuid
from datetime import timedelta

import pytest
from django.conf import settings as django_settings
from django.db import close_old_connections
from django.test import Client
from django.utils import timezone

from apps.billing.credit import credit_allowance
from apps.guests import service
from apps.guests.models import GuestClaim, GuestDailySpend, GuestReservation, GuestWorkspace
from apps.guests.policy import GuestPolicyUnavailable, current_policy
from apps.guests.service import GuestRefusal
from apps.guests.tasks import expire_guest_workspaces
from apps.identity.models import Membership, User
from apps.keys.mint import mint_api_key
from apps.tenancy.models import Tenant

HOLD = 500_000  # $0.50 per run
BUDGET = 10_000_000  # $10, Travis's per-guest budget

POSTGRES = "postgresql" in django_settings.DATABASES["default"].get("ENGINE", "")


@pytest.fixture
def guest_tenant(db):
    return Tenant.objects.create(slug=f"guests-{uuid.uuid4().hex[:8]}", display_name="Guests")


@pytest.fixture
def policy(settings, guest_tenant):
    settings.GUEST_ENABLED = True
    settings.GUEST_TENANT_SLUG = guest_tenant.slug
    settings.GUEST_BUDGET_USD = "10"
    settings.GUEST_RUN_HOLD_USD = "0.50"
    settings.GUEST_GLOBAL_DAILY_USD = "1000"
    settings.GUEST_MAX_CONCURRENT_RUNS = "2"
    settings.GUEST_TTL_HOURS = "72"
    settings.GUEST_MAX_NEW_WORKSPACES_PER_DAY = "1000"
    settings.GUEST_CLAIM_CONTINUATION_SECONDS = "600"
    return settings


@pytest.fixture
def api(policy, guest_tenant):
    client = Client()
    minted = mint_api_key(guest_tenant, scopes=["guest:admit"])
    client.defaults["HTTP_AUTHORIZATION"] = f"Bearer {minted.plaintext}"
    return client


def _post(client: Client, path: str, body: dict | None = None):
    return client.post(f"/internal/guest{path}", body or {}, content_type="application/json")


def _account(name: str) -> tuple[User, Tenant]:
    tenant = Tenant.objects.create(slug=f"{name}-{uuid.uuid4().hex[:8]}", display_name=name)
    user = User.objects.create(workos_user_id=f"user_{uuid.uuid4().hex}", email=f"{name}@example.test")
    Membership.objects.create(tenant=tenant, user=user, role=Membership.Role.OWNER)
    return user, tenant


def _started(api: Client) -> dict:
    response = _post(api, "/workspaces")
    assert response.status_code == 201, response.content
    return response.json()


def _reserve(api: Client, workspace: dict, run_key: str):
    return _post(
        api,
        "/reservations",
        {"workspaceId": workspace["workspaceId"], "epoch": workspace["epoch"], "runKey": run_key},
    )


# ---------------------------------------------------------------------------
# Policy: off by default, fail closed, names what is missing
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_guests_are_off_by_default_even_for_a_valid_key(guest_tenant):
    client = Client()
    minted = mint_api_key(guest_tenant, scopes=["guest:admit"])
    client.defaults["HTTP_AUTHORIZATION"] = f"Bearer {minted.plaintext}"
    response = _post(client, "/workspaces")
    assert response.status_code == 503
    assert response.json()["code"] == "guest_disabled"
    assert GuestWorkspace.objects.count() == 0


def test_the_per_guest_budget_defaults_to_ten_dollars_and_nothing_else_does(settings):
    settings.GUEST_ENABLED = True
    settings.GUEST_TENANT_SLUG = "guests"
    for name in (
        "GUEST_RUN_HOLD_USD",
        "GUEST_GLOBAL_DAILY_USD",
        "GUEST_MAX_CONCURRENT_RUNS",
        "GUEST_TTL_HOURS",
        "GUEST_MAX_NEW_WORKSPACES_PER_DAY",
        "GUEST_CLAIM_CONTINUATION_SECONDS",
    ):
        setattr(settings, name, "")
    assert django_settings.GUEST_BUDGET_USD == "10"
    with pytest.raises(GuestPolicyUnavailable) as refused:
        current_policy()
    assert refused.value.code == "guest_policy_incomplete"
    assert set(refused.value.missing) == {
        "GUEST_RUN_HOLD_USD",
        "GUEST_GLOBAL_DAILY_USD",
        "GUEST_MAX_CONCURRENT_RUNS",
        "GUEST_TTL_HOURS",
        "GUEST_MAX_NEW_WORKSPACES_PER_DAY",
        "GUEST_CLAIM_CONTINUATION_SECONDS",
    }


@pytest.mark.parametrize("hold", ["0", "10.01", "-1", "nan", "lots"])
def test_a_hold_of_nothing_or_more_than_the_budget_is_a_configuration_error(policy, hold):
    policy.GUEST_RUN_HOLD_USD = hold
    with pytest.raises(GuestPolicyUnavailable) as refused:
        current_policy()
    assert "GUEST_RUN_HOLD_USD" in refused.value.missing


@pytest.mark.django_db
def test_an_incomplete_policy_answers_503_with_the_missing_names(api, policy):
    policy.GUEST_TTL_HOURS = ""
    response = _post(api, "/workspaces")
    assert response.status_code == 503
    assert response.json()["code"] == "guest_policy_incomplete"
    assert response.json()["missing"] == ["GUEST_TTL_HOURS"]


# ---------------------------------------------------------------------------
# Admission of the calling server
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_only_a_guest_tenant_key_with_the_scope_is_admitted(policy):
    assert _post(Client(), "/workspaces").status_code == 401

    other = Tenant.objects.create(slug=f"founder-{uuid.uuid4().hex[:8]}", display_name="Founder")
    foreign = Client()
    foreign.defaults["HTTP_AUTHORIZATION"] = f"Bearer {mint_api_key(other, scopes=['*']).plaintext}"
    assert _post(foreign, "/workspaces").status_code == 403

    guest = Tenant.objects.get(slug=policy.GUEST_TENANT_SLUG)
    unscoped = Client()
    unscoped.defaults["HTTP_AUTHORIZATION"] = (
        f"Bearer {mint_api_key(guest, scopes=['billing:read']).plaintext}"
    )
    assert _post(unscoped, "/workspaces").status_code == 403
    assert GuestWorkspace.objects.count() == 0


# ---------------------------------------------------------------------------
# Start and resolve (GUEST-01 at the owner)
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_two_visitors_get_disjoint_workspaces_in_the_guest_tenant(api, guest_tenant):
    first, second = _started(api), _started(api)
    assert first["workspaceId"] != second["workspaceId"]
    assert first["projectSlug"] != second["projectSlug"]
    assert first["credential"] != second["credential"]
    assert first["tenantSlug"] == second["tenantSlug"] == guest_tenant.slug
    assert first["budget"] == {
        "limitMicros": BUDGET,
        "spentMicros": 0,
        "heldMicros": 0,
        "remainingMicros": BUDGET,
    }
    # Only the digest is kept.
    stored = GuestWorkspace.objects.get(pk=first["workspaceId"])
    assert stored.credential_digest == service.digest(first["credential"])
    assert first["credential"] not in str(GuestWorkspace.objects.values())

    resolved = _post(api, "/workspaces/resolve", {"credential": second["credential"]}).json()
    assert resolved["workspaceId"] == second["workspaceId"]
    assert "credential" not in resolved


@pytest.mark.django_db
def test_every_unusable_credential_is_refused_the_same_way(api):
    started = _started(api)
    forged = "thg_" + "A" * 43
    for credential in ["", "nonsense", forged, started["credential"] + "x"]:
        response = _post(api, "/workspaces/resolve", {"credential": credential})
        assert response.status_code == 401
        assert response.json()["code"] == "guest_credential_invalid"

    GuestWorkspace.objects.filter(pk=started["workspaceId"]).update(
        expires_at=timezone.now() - timedelta(seconds=1)
    )
    response = _post(api, "/workspaces/resolve", {"credential": started["credential"]})
    assert response.status_code == 401
    assert response.json()["code"] == "guest_credential_invalid"


@pytest.mark.django_db
def test_new_workspaces_stop_at_the_daily_limit(api, policy):
    policy.GUEST_MAX_NEW_WORKSPACES_PER_DAY = "2"
    _started(api), _started(api)
    response = _post(api, "/workspaces")
    assert response.status_code == 429
    assert response.json()["code"] == "guest_workspace_rate_limited"
    assert GuestWorkspace.objects.count() == 2


@pytest.mark.django_db
def test_no_credential_reaches_the_logs(api, caplog):
    caplog.set_level(logging.DEBUG)
    started = _started(api)
    _post(api, "/workspaces/resolve", {"credential": started["credential"]})
    ticket = _post(api, "/claims/continuations", {"credential": started["credential"]}).json()
    assert started["credential"] not in caplog.text
    assert ticket["continuation"] not in caplog.text


# ---------------------------------------------------------------------------
# Budget (GUEST-02 at the owner)
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_a_retried_admission_holds_once(api):
    workspace = _started(api)
    first = _reserve(api, workspace, "run-1")
    again = _reserve(api, workspace, "run-1")
    assert first.status_code == 201 and again.status_code == 200
    assert first.json()["reservationId"] == again.json()["reservationId"]
    assert GuestWorkspace.objects.get(pk=workspace["workspaceId"]).held_micros == HOLD


@pytest.mark.django_db
def test_runs_in_flight_stop_at_the_concurrency_limit(api):
    workspace = _started(api)
    assert _reserve(api, workspace, "a").status_code == 201
    assert _reserve(api, workspace, "b").status_code == 201
    third = _reserve(api, workspace, "c")
    assert third.status_code == 429 and third.json()["code"] == "guest_concurrency_limited"

    _post(api, f"/reservations/{_reserve(api, workspace, 'a').json()['reservationId']}/release")
    assert _reserve(api, workspace, "c").status_code == 201


@pytest.mark.django_db
def test_ten_dollars_buys_twenty_half_dollar_runs_and_no_twenty_first(api):
    workspace = _started(api)
    for n in range(20):
        reserved = _reserve(api, workspace, f"run-{n}")
        assert reserved.status_code == 201, (n, reserved.content)
        settled = _post(api, f"/reservations/{reserved.json()['reservationId']}/settle", {"costMicros": HOLD})
        assert settled.status_code == 200
    refused = _reserve(api, workspace, "run-20")
    assert refused.status_code == 402
    assert refused.json()["code"] == "guest_budget_exhausted"
    stored = GuestWorkspace.objects.get(pk=workspace["workspaceId"])
    assert (stored.spent_micros, stored.held_micros) == (BUDGET, 0)


@pytest.mark.django_db
def test_a_run_that_overruns_its_hold_is_recorded_at_its_real_cost(api):
    workspace = _started(api)
    reserved = _reserve(api, workspace, "big").json()
    _post(api, f"/reservations/{reserved['reservationId']}/settle", {"costMicros": 9_800_000})
    stored = GuestWorkspace.objects.get(pk=workspace["workspaceId"])
    assert (stored.spent_micros, stored.held_micros) == (9_800_000, 0)
    # $0.20 is left, less than one hold, so no new paid work starts.
    assert _reserve(api, workspace, "next").json()["code"] == "guest_budget_exhausted"


@pytest.mark.django_db
def test_settling_is_idempotent_and_a_closed_reservation_stays_closed(api):
    workspace = _started(api)
    reservation = _reserve(api, workspace, "r").json()["reservationId"]
    assert _post(api, f"/reservations/{reservation}/settle", {"costMicros": 120}).status_code == 200
    assert _post(api, f"/reservations/{reservation}/settle", {"costMicros": 120}).status_code == 200
    assert _post(api, f"/reservations/{reservation}/settle", {"costMicros": 121}).status_code == 409
    assert _post(api, f"/reservations/{reservation}/release").status_code == 409
    assert GuestWorkspace.objects.get(pk=workspace["workspaceId"]).spent_micros == 120
    negative = _reserve(api, workspace, "s").json()["reservationId"]
    assert _post(api, f"/reservations/{negative}/settle", {"costMicros": -1}).status_code == 400


@pytest.mark.django_db
def test_the_global_daily_cap_spans_every_guest(api, policy):
    policy.GUEST_GLOBAL_DAILY_USD = "1.00"
    first, second = _started(api), _started(api)
    assert _reserve(api, first, "a").status_code == 201
    assert _reserve(api, second, "b").status_code == 201
    refused = _reserve(api, second, "c")
    assert refused.status_code == 503
    assert refused.json()["code"] == "guest_global_budget_exhausted"


@pytest.mark.django_db
def test_a_stale_epoch_or_unknown_workspace_cannot_reserve(api):
    workspace = _started(api)
    stale = {**workspace, "epoch": workspace["epoch"] + 1}
    assert _reserve(api, stale, "a").json()["code"] == "guest_epoch_stale"
    unknown = {**workspace, "workspaceId": str(uuid.uuid4())}
    assert _reserve(api, unknown, "a").status_code == 404
    assert _reserve(api, workspace, "bad key with spaces").status_code == 400


# ---------------------------------------------------------------------------
# Claim (GUEST-03 / GUEST-04 at the owner)
# ---------------------------------------------------------------------------


def _ticket(api: Client, workspace: dict) -> str:
    response = _post(api, "/claims/continuations", {"credential": workspace["credential"]})
    assert response.status_code == 201, response.content
    return response.json()["continuation"]


def _claim(api: Client, workspace: dict, ticket: str, user: User, tenant: Tenant):
    return _post(
        api,
        "/claims",
        {
            "continuation": ticket,
            "credential": workspace["credential"],
            "workosUserId": user.workos_user_id,
            "tenantSlug": tenant.slug,
        },
    )


@pytest.mark.django_db
def test_a_claim_freezes_new_runs_and_the_rightful_account_replays_it(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    ticket = _ticket(api, workspace)

    first = _claim(api, workspace, ticket, user, tenant)
    assert first.status_code == 201, first.content
    assert first.json()["state"] == "committing"
    assert first.json()["source"]["projectSlug"] == workspace["projectSlug"]
    assert first.json()["target"] == {"tenantSlug": tenant.slug}

    replay = _claim(api, workspace, ticket, user, tenant)
    assert replay.status_code == 200
    assert replay.json()["claimId"] == first.json()["claimId"]

    frozen = _reserve(api, workspace, "during-claim")
    assert frozen.status_code == 409 and frozen.json()["code"] == "guest_workspace_frozen"


@pytest.mark.django_db
def test_a_second_account_cannot_take_claimed_work(api):
    workspace = _started(api)
    keeper, keeper_tenant = _account("keeper")
    thief, thief_tenant = _account("thief")
    ticket = _ticket(api, workspace)
    assert _claim(api, workspace, ticket, keeper, keeper_tenant).status_code == 201
    taken = _claim(api, workspace, ticket, thief, thief_tenant)
    assert taken.status_code == 409 and taken.json()["code"] == "guest_claim_taken"
    assert GuestClaim.objects.get().user_id == keeper.id


@pytest.mark.django_db
def test_claim_refusals_write_nothing(api, guest_tenant):
    workspace = _started(api)
    user, tenant = _account("keeper")
    outsider = Tenant.objects.create(slug=f"other-{uuid.uuid4().hex[:8]}", display_name="Other")
    ticket = _ticket(api, workspace)

    cases = [
        (dict(workosUserId="user_unknown", tenantSlug=tenant.slug), 403, "guest_claim_account_unknown"),
        (dict(workosUserId=user.workos_user_id, tenantSlug=outsider.slug), 403, "guest_claim_account_not_member"),
        (dict(workosUserId=user.workos_user_id, tenantSlug=guest_tenant.slug), 403, "guest_claim_into_guest_tenant"),
        (dict(continuation="thc_" + "B" * 43), 401, "guest_continuation_invalid"),
        (dict(credential="thg_" + "C" * 43), 401, "guest_credential_invalid"),
    ]
    base = {
        "continuation": ticket,
        "credential": workspace["credential"],
        "workosUserId": user.workos_user_id,
        "tenantSlug": tenant.slug,
    }
    for change, status, code in cases:
        response = _post(api, "/claims", {**base, **change})
        assert (response.status_code, response.json()["code"]) == (status, code), change
    assert GuestClaim.objects.count() == 0
    assert GuestWorkspace.objects.get(pk=workspace["workspaceId"]).state == "active"


@pytest.mark.django_db
def test_an_expired_or_used_continuation_is_refused(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    ticket = _ticket(api, workspace)
    service.GuestClaimContinuation.objects.update(expires_at=timezone.now() - timedelta(seconds=1))
    expired = _claim(api, workspace, ticket, user, tenant)
    assert expired.status_code == 401 and expired.json()["code"] == "guest_continuation_expired"

    fresh = _ticket(api, workspace)
    assert _claim(api, workspace, fresh, user, tenant).status_code == 201
    claim_id = GuestClaim.objects.get().id
    assert _post(api, f"/claims/{claim_id}/abandon").status_code == 200
    # The used ticket cannot start a second claim after the first is abandoned.
    used = _claim(api, workspace, fresh, user, tenant)
    assert used.status_code == 401 and used.json()["code"] == "guest_continuation_used"


@pytest.mark.django_db
def test_abandoning_a_claim_returns_the_visitor_to_the_same_work(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    claim = _claim(api, workspace, _ticket(api, workspace), user, tenant).json()
    abandoned = _post(api, f"/claims/{claim['claimId']}/abandon")
    assert abandoned.json()["state"] == "abandoned"
    resolved = _post(api, "/workspaces/resolve", {"credential": workspace["credential"]}).json()
    assert resolved["state"] == "active" and resolved["workspaceId"] == workspace["workspaceId"]
    assert _reserve(api, workspace, "after").status_code == 201


@pytest.mark.django_db
def test_completion_waits_for_in_flight_runs_then_revokes_the_credential(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    reservation = _reserve(api, workspace, "in-flight").json()["reservationId"]
    ticket = _ticket(api, workspace)
    claim = _claim(api, workspace, ticket, user, tenant).json()
    mapping = {"guest:thread:1": "account:thread:9", "guest:message:2": "account:message:8"}

    blocked = _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": mapping})
    assert blocked.status_code == 409 and blocked.json()["code"] == "guest_claim_runs_in_flight"

    # The in-flight run settles during the drain.
    assert _post(api, f"/reservations/{reservation}/settle", {"costMicros": 300_000}).status_code == 200
    done = _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": mapping, "receipt": {"objects": 2}})
    assert done.status_code == 200, done.content
    assert done.json()["state"] == "complete" and done.json()["mapping"] == mapping
    again = _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": mapping})
    assert again.status_code == 200
    changed = _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": {"a": "b"}})
    assert changed.status_code == 409

    revoked = _post(api, "/workspaces/resolve", {"credential": workspace["credential"]})
    assert revoked.status_code == 401
    stored = GuestWorkspace.objects.get(pk=workspace["workspaceId"])
    assert (stored.state, stored.credential_digest, stored.epoch) == ("claimed", None, 2)
    # The rightful account replaying its claim still gets it; a made-up ticket does not.
    replay = _claim(api, workspace, ticket, user, tenant)
    assert replay.status_code == 200 and replay.json()["claimId"] == claim["claimId"]
    assert _claim(api, workspace, "thc_" + "D" * 43, user, tenant).status_code == 401


@pytest.mark.django_db
def test_a_mapping_must_be_a_non_empty_bijection(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    claim = _claim(api, workspace, _ticket(api, workspace), user, tenant).json()
    for mapping in [{}, {"a": "x", "b": "x"}, {"a": ""}, {"a": 1}]:
        response = _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": mapping})
        assert response.status_code in (400, 422), mapping


@pytest.mark.django_db
def test_guest_spend_never_reaches_the_claiming_account(api):
    workspace = _started(api)
    user, tenant = _account("keeper")
    today = timezone.now().date()
    before = credit_allowance(tenant.id, today)

    for n in range(3):
        reservation = _reserve(api, workspace, f"r{n}").json()["reservationId"]
        _post(api, f"/reservations/{reservation}/settle", {"costMicros": 2_000_000})
    claim = _claim(api, workspace, _ticket(api, workspace), user, tenant).json()
    _post(api, f"/claims/{claim['claimId']}/complete", {"mapping": {"g": "a"}})

    after = credit_allowance(tenant.id, today)
    assert after.used_usd == before.used_usd == 0
    assert GuestWorkspace.objects.get(pk=workspace["workspaceId"]).spent_micros == 6_000_000


# ---------------------------------------------------------------------------
# Expiry and purge (GUEST-06 at the owner)
# ---------------------------------------------------------------------------


@pytest.mark.django_db
def test_expiry_revokes_releases_holds_and_spares_a_claim_in_progress(api):
    idle, claiming = _started(api), _started(api)
    _reserve(api, idle, "held")
    user, tenant = _account("keeper")
    _claim(api, claiming, _ticket(api, claiming), user, tenant)
    GuestWorkspace.objects.update(expires_at=timezone.now() - timedelta(minutes=1))

    assert expire_guest_workspaces() == 1
    expired = GuestWorkspace.objects.get(pk=idle["workspaceId"])
    assert (expired.state, expired.credential_digest, expired.held_micros) == ("expired", None, 0)
    assert GuestReservation.objects.get(run_key="held").state == "released"
    assert GuestDailySpend.objects.get().held_micros == 0
    assert GuestWorkspace.objects.get(pk=claiming["workspaceId"]).state == "claiming"

    pending = api.get("/internal/guest/purges").json()["workspaces"]
    assert [w["workspaceId"] for w in pending] == [idle["workspaceId"]]
    assert _post(api, f"/purges/{idle['workspaceId']}").status_code == 200
    assert api.get("/internal/guest/purges").json()["workspaces"] == []
    assert _post(api, f"/purges/{claiming['workspaceId']}").status_code == 409


# ---------------------------------------------------------------------------
# Concurrency (Postgres row locks)
# ---------------------------------------------------------------------------


def _race(count: int, attempt) -> list:
    barrier = threading.Barrier(count)
    results: list = [None] * count

    def run(index: int) -> None:
        try:
            barrier.wait()
            results[index] = attempt(index)
        except GuestRefusal as exc:
            results[index] = exc.code
        finally:
            close_old_connections()

    threads = [threading.Thread(target=run, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


@pytest.mark.skipif(not POSTGRES, reason="row locks need Postgres")
@pytest.mark.django_db(transaction=True)
def test_concurrent_reservations_never_exceed_the_budget(policy):
    policy.GUEST_MAX_CONCURRENT_RUNS = "100"
    started = service.start_workspace()
    workspace = started.workspace
    # $1.40 left: room for two $0.50 holds, not three.
    GuestWorkspace.objects.filter(pk=workspace.pk).update(spent_micros=BUDGET - 1_400_000)

    results = _race(
        12,
        lambda i: service.reserve(workspace_id=workspace.pk, epoch=1, run_key=f"run-{i}")[1],
    )
    assert results.count(True) == 2, results
    assert results.count("guest_budget_exhausted") == 10
    stored = GuestWorkspace.objects.get(pk=workspace.pk)
    assert stored.held_micros == 2 * HOLD
    assert GuestReservation.objects.filter(workspace=workspace).count() == 2
    assert GuestDailySpend.objects.get().held_micros == 2 * HOLD


@pytest.mark.skipif(not POSTGRES, reason="row locks need Postgres")
@pytest.mark.django_db(transaction=True)
def test_concurrent_retries_of_one_run_hold_once(policy):
    workspace = service.start_workspace().workspace
    results = _race(
        8, lambda i: str(service.reserve(workspace_id=workspace.pk, epoch=1, run_key="same")[0].id)
    )
    assert len(set(results)) == 1, results
    assert GuestWorkspace.objects.get(pk=workspace.pk).held_micros == HOLD


@pytest.mark.skipif(not POSTGRES, reason="row locks need Postgres")
@pytest.mark.django_db(transaction=True)
def test_concurrent_claims_by_two_accounts_have_one_winner(policy):
    started = service.start_workspace()
    accounts = [_account("first"), _account("second")]
    ticket = service.issue_continuation(started.credential).plaintext

    def attempt(i: int):
        user, tenant = accounts[i % 2]
        record, _created = service.claim(
            continuation=ticket,
            credential=started.credential,
            workos_user_id=user.workos_user_id,
            account_tenant_slug=tenant.slug,
        )
        return str(record.user_id)

    results = _race(6, attempt)
    winners = {r for r in results if r != "guest_claim_taken"}
    assert len(winners) == 1, results
    assert GuestClaim.objects.count() == 1
    assert str(GuestClaim.objects.get().user_id) in winners


@pytest.mark.skipif(not POSTGRES, reason="row locks need Postgres")
@pytest.mark.django_db(transaction=True)
def test_concurrent_starts_stop_at_the_daily_limit(policy):
    policy.GUEST_MAX_NEW_WORKSPACES_PER_DAY = "3"
    results = _race(10, lambda i: service.start_workspace().workspace.pk is not None)
    assert results.count(True) == 3, results
    assert GuestWorkspace.objects.count() == 3
