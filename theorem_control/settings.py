"""Django settings for theorem_control — SPEC-THEOREM-CONTROL-PLANE-1.0."""

from __future__ import annotations

from pathlib import Path

import environ

BASE_DIR = Path(__file__).resolve().parent.parent

env = environ.Env(
    DEBUG=(bool, False),
    DISABLE_SERVER_SIDE_CURSORS=(bool, True),
    CONN_MAX_AGE=(int, 0),
)

environ.Env.read_env(BASE_DIR / ".env")

SECRET_KEY = env("SECRET_KEY", default="dev-insecure-change-me")
DEBUG = env("DEBUG")
ALLOWED_HOSTS = env.list("ALLOWED_HOSTS", default=["*"])

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    # Control-plane apps
    "apps.tenancy",
    "apps.identity",
    "apps.billing",
    "apps.keys",
    "apps.orchestration",
    "apps.competence",
    "apps.observation",
    "apps.support",
    "apps.layout",
    "apps.rendering",
    "apps.extraction",
    "theorem_control.rl",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "apps.layout.middleware.LayoutRequestBudgetMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "theorem_control.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "theorem_control.wsgi.application"

# ---------------------------------------------------------------------------
# Database — direct Neon Postgres (D10)
# CONN_MAX_AGE=0 avoids holding connections across requests. Schema `control`
# is selected via a startup search_path option; Neon's pooler rejects that
# option, so the deployed DATABASE_URL must target the direct endpoint.
# ---------------------------------------------------------------------------
_db_url = env("DATABASE_URL", default=f"sqlite:///{BASE_DIR / 'db.sqlite3'}")
DATABASES = {"default": env.db_url_config(_db_url)}
DATABASES["default"]["DISABLE_SERVER_SIDE_CURSORS"] = env("DISABLE_SERVER_SIDE_CURSORS")
DATABASES["default"]["CONN_MAX_AGE"] = env("CONN_MAX_AGE")

if DATABASES["default"].get("ENGINE", "").endswith("postgresql"):
    DATABASES["default"].setdefault("OPTIONS", {})
    # Keep Django migrations and ORM inside the control schema only.
    existing = DATABASES["default"]["OPTIONS"].get("options", "")
    search = "-c search_path=control,public"
    DATABASES["default"]["OPTIONS"]["options"] = f"{existing} {search}".strip()

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"
    },
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ---------------------------------------------------------------------------
# External services (stubs tolerate absence)
# ---------------------------------------------------------------------------
WORKOS_API_KEY = env("WORKOS_API_KEY", default="")
WORKOS_CLIENT_ID = env("WORKOS_CLIENT_ID", default="")
# No default: without the secret every webhook delivery is refused.
WORKOS_WEBHOOK_SECRET = env("WORKOS_WEBHOOK_SECRET", default="")
WORKOS_EVENTS_SYNC_INTERVAL_SECONDS = env.int("WORKOS_EVENTS_SYNC_INTERVAL_SECONDS", default=60)
# The tenant that existed before WorkOS. The sync waits until bind_workos_owner
# has given it its organization, so the owner never gets a second tenant.
# Empty turns the wait off.
WORKOS_OWNER_TENANT_SLUG = env("WORKOS_OWNER_TENANT_SLUG", default="Travis-Gilbert")

STRIPE_API_KEY = env("STRIPE_API_KEY", default="")
STRIPE_WEBHOOK_SECRET = env("STRIPE_WEBHOOK_SECRET", default="")

# RunPod is an explicitly configured Serverless executor. Keeping the endpoint
# identifier separate from the API key lets the same deployment route only the
# intended Theorem worker image.
RUNPOD_API_KEY = env("RUNPOD_API_KEY", default="")
RUNPOD_SERVERLESS_ENDPOINT_ID = env("RUNPOD_SERVERLESS_ENDPOINT_ID", default="")
RUNPOD_API_BASE = env("RUNPOD_API_BASE", default="https://api.runpod.ai/v2")
RUNPOD_REQUEST_TIMEOUT_SECONDS = env.float(
    "RUNPOD_REQUEST_TIMEOUT_SECONDS", default=30.0
)
RUNPOD_JOB_TIMEOUT_SECONDS = env.int("RUNPOD_JOB_TIMEOUT_SECONDS", default=900)
RUNPOD_POLL_INTERVAL_SECONDS = env.float("RUNPOD_POLL_INTERVAL_SECONDS", default=5.0)
# This is a provenance identifier, not a registry credential. It must be an
# immutable image digest for the worker serving RUNPOD_SERVERLESS_ENDPOINT_ID.
RUNPOD_WORKER_IMAGE_DIGEST = env("RUNPOD_WORKER_IMAGE_DIGEST", default="")
RUNPOD_EXTRACTION_ENDPOINT_ID = env("RUNPOD_EXTRACTION_ENDPOINT_ID", default="")
RUNPOD_EXTRACTION_IMAGE_DIGEST = env("RUNPOD_EXTRACTION_IMAGE_DIGEST", default="")
# The scientific Python worker (runpod/theorem_scientific_python_worker) runs
# Theorem computation bundles on its own GPU endpoint. Its price per second is
# the endpoint GPU class's RunPod rate: budgets are refused against
# timeout_seconds x price, and actual cost is RunPod's executionTime x price.
RUNPOD_SCIENTIFIC_ENDPOINT_ID = env("RUNPOD_SCIENTIFIC_ENDPOINT_ID", default="")
RUNPOD_SCIENTIFIC_IMAGE_DIGEST = env("RUNPOD_SCIENTIFIC_IMAGE_DIGEST", default="")
RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD = env(
    "RUNPOD_SCIENTIFIC_PRICE_PER_SECOND_USD", default="0"
)
# The operator's RunPod limits for scientific jobs: one job's estimate, and
# what every tenant's jobs cost together in a calendar month.
RUNPOD_SCIENTIFIC_MAX_JOB_USD = env("RUNPOD_SCIENTIFIC_MAX_JOB_USD", default="5")
RUNPOD_SCIENTIFIC_MONTHLY_USD = env("RUNPOD_SCIENTIFIC_MONTHLY_USD", default="50")
# A scientific job placed on a Pod of its own: the GPU, cloud, disk and the
# hourly price that bounds its estimate.
RUNPOD_SCIENTIFIC_POD_GPU_TYPE = env(
    "RUNPOD_SCIENTIFIC_POD_GPU_TYPE", default="NVIDIA GeForce RTX 4090"
)
RUNPOD_SCIENTIFIC_POD_CLOUD_TYPE = env("RUNPOD_SCIENTIFIC_POD_CLOUD_TYPE", default="SECURE")
RUNPOD_SCIENTIFIC_POD_DISK_GB = env.int("RUNPOD_SCIENTIFIC_POD_DISK_GB", default=40)
RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD = env(
    "RUNPOD_SCIENTIFIC_POD_PRICE_PER_HOUR_USD", default="0"
)
# The RunPod container registry credential (its id) a Pod pulls a private
# image with, such as one on registry.fly.io; empty for a public image.
RUNPOD_SCIENTIFIC_POD_REGISTRY_AUTH_ID = env("RUNPOD_SCIENTIFIC_POD_REGISTRY_AUTH_ID", default="")
RUNPOD_PODS_API_BASE = env("RUNPOD_PODS_API_BASE", default="https://api.runpod.io/v2")
RL_RUNPOD_IMAGE_DIGEST = env("RL_RUNPOD_IMAGE_DIGEST", default="")
RL_RUNPOD_GPU_TYPE = env("RL_RUNPOD_GPU_TYPE", default="NVIDIA GeForce RTX 4090")
RL_RUNPOD_CLOUD_TYPE = env("RL_RUNPOD_CLOUD_TYPE", default="SECURE")
RL_RUNPOD_POLL_INTERVAL_SECONDS = env.float(
    "RL_RUNPOD_POLL_INTERVAL_SECONDS", default=15.0
)
RL_RUNPOD_DEADLINE_SECONDS = env.int("RL_RUNPOD_DEADLINE_SECONDS", default=6 * 60 * 60)
RL_EVAL_DEADLINE_SECONDS = env.int("RL_EVAL_DEADLINE_SECONDS", default=2 * 60 * 60)
OFFLOAD_EXECUTION_MODE = env("OFFLOAD_EXECUTION_MODE", default="stub").strip().lower()
R_OFFLOAD_EXECUTION_MODE = (
    env("R_OFFLOAD_EXECUTION_MODE", default="stub").strip().lower()
)
RENV_LOCKFILE_PATH = env("RENV_LOCKFILE_PATH", default=str(BASE_DIR / "renv.lock"))

# Neon Object Storage is S3-compatible. Only trusted Fly services receive
# these credentials; RunPod receives operation-scoped presigned URLs instead.
ARTIFACT_S3_ENDPOINT_URL = env("ARTIFACT_S3_ENDPOINT_URL", default="")
ARTIFACT_S3_ACCESS_KEY_ID = env("ARTIFACT_S3_ACCESS_KEY_ID", default="")
ARTIFACT_S3_SECRET_ACCESS_KEY = env("ARTIFACT_S3_SECRET_ACCESS_KEY", default="")
ARTIFACT_S3_REGION = env("ARTIFACT_S3_REGION", default="")
ARTIFACT_S3_BUCKET = env("ARTIFACT_S3_BUCKET", default="")
ARTIFACT_PRESIGN_SECONDS = env.int("ARTIFACT_PRESIGN_SECONDS", default=900)
ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS = env.bool("ARTIFACT_IMMUTABLE_OFFLOAD_RESULTS", default=False)
ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID = env("ARTIFACT_DOWNLOAD_S3_ACCESS_KEY_ID", default="")
ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY = env("ARTIFACT_DOWNLOAD_S3_SECRET_ACCESS_KEY", default="")
ARTIFACT_MAX_BYTES = env.int("ARTIFACT_MAX_BYTES", default=64 * 1024 * 1024)
EXTRACTION_MAX_INPUT_BYTES = env.int(
    "EXTRACTION_MAX_INPUT_BYTES", default=ARTIFACT_MAX_BYTES // 4
)
EXTRACTION_SWEEP_INTERVAL_SECONDS = env.int(
    "EXTRACTION_SWEEP_INTERVAL_SECONDS", default=300
)
EXTRACTION_FRONTIER_BINDINGS = env.json("EXTRACTION_FRONTIER_BINDINGS", default=[])

THEOREM_API_BASE = env("THEOREM_API_BASE", default="http://127.0.0.1:8080")
THEOREM_MACHINE_KEY = env("THEOREM_MACHINE_KEY", default="")
THEOREM_MACHINE_KEY_PASSAGES = env("THEOREM_MACHINE_KEY_PASSAGES", default="")

# Store provisioning (apps.tenancy.provisioning). Signup builds each tenant a
# RustyRed store on Fly in the Theorem org. FLY_API_TOKEN is an org deploy
# token and the only secret involved; the store gets the front's public
# session-verifying key, never a credential. Provisioning stays off until all
# three of FLY_API_TOKEN, STORE_IMAGE and STORE_SESSION_VERIFYING_KEYS_HEX are set.
FLY_API_TOKEN = env("FLY_API_TOKEN", default="")
FLY_API_BASE = env("FLY_API_BASE", default="https://api.machines.dev/v1")
FLY_ORG_SLUG = env("FLY_ORG_SLUG", default="theorem-620")
STORE_IMAGE = env("STORE_IMAGE", default="")
STORE_SESSION_VERIFYING_KEYS_HEX = env("STORE_SESSION_VERIFYING_KEYS_HEX", default="")
STORE_FLY_APP_PREFIX = env("STORE_FLY_APP_PREFIX", default="theorem-store")
STORE_REGION = env("STORE_REGION", default="iad")
STORE_CPUS = env.int("STORE_CPUS", default=2)
STORE_MEMORY_MB = env.int("STORE_MEMORY_MB", default=4096)
STORE_VOLUME_GB = env.int("STORE_VOLUME_GB", default=10)
STORE_PROVISION_TIMEOUT_SECONDS = env.int("STORE_PROVISION_TIMEOUT_SECONDS", default=600)
# A placement left in provisioning this long with no attempt touching it lost
# its build job (a broker outage at signup, a worker killed mid-run); the sweep
# queues it again. Longer than one attempt plus the longest retry backoff.
STORE_PROVISION_STRANDED_AFTER_SECONDS = env.int(
    "STORE_PROVISION_STRANDED_AFTER_SECONDS", default=30 * 60
)
STORE_PROVISION_SWEEP_INTERVAL_SECONDS = env.int(
    "STORE_PROVISION_SWEEP_INTERVAL_SECONDS", default=5 * 60
)

# Coding environments (apps.tenancy.environment). Signup also gives each
# tenant one Fly Sprite running the sprite bundle (the environment host and
# code mode behind a router) and binds the tenant's store to it. SPRITES_TOKEN
# (a Sprites org token) and ENVIRONMENT_TOKEN_KEY are the secrets: the key
# derives each sprite's two credentials, which are never stored.
# ENVIRONMENT_BUNDLE_SHA256 pins the linux x86_64 bundle every sprite installs.
# Bundles live in a private Tigris bucket on Fly, stored under their digest
# (manage.py publish_environment_bundle); each sprite downloads its bundle
# through a short-lived presigned link, so the bucket keys never leave Django.
# Environments stay off until every one of these but the endpoint and region
# is set.
SPRITES_TOKEN = env("SPRITES_TOKEN", default="")
SPRITES_API_BASE = env("SPRITES_API_BASE", default="https://api.sprites.dev")
ENVIRONMENT_SPRITE_PREFIX = env("ENVIRONMENT_SPRITE_PREFIX", default="theorem-env")
ENVIRONMENT_BUNDLE_SHA256 = env("ENVIRONMENT_BUNDLE_SHA256", default="")
ENVIRONMENT_HOST_BUCKET = env("ENVIRONMENT_HOST_BUCKET", default="")
ENVIRONMENT_HOST_S3_ENDPOINT_URL = env(
    "ENVIRONMENT_HOST_S3_ENDPOINT_URL", default="https://fly.storage.tigris.dev"
)
ENVIRONMENT_HOST_S3_REGION = env("ENVIRONMENT_HOST_S3_REGION", default="auto")
ENVIRONMENT_HOST_S3_ACCESS_KEY_ID = env("ENVIRONMENT_HOST_S3_ACCESS_KEY_ID", default="")
ENVIRONMENT_HOST_S3_SECRET_ACCESS_KEY = env(
    "ENVIRONMENT_HOST_S3_SECRET_ACCESS_KEY", default=""
)
ENVIRONMENT_TOKEN_KEY = env("ENVIRONMENT_TOKEN_KEY", default="")
ENVIRONMENT_READY_TIMEOUT_SECONDS = env.int("ENVIRONMENT_READY_TIMEOUT_SECONDS", default=180)

# Empty VALKEY_URL/REDIS_URL → tenant_cache uses in-memory dict (tests / no Redis).
VALKEY_URL = env("VALKEY_URL", default=env("REDIS_URL", default=""))
REDIS_URL = VALKEY_URL
# The Valkey the Rust front reads control:org:* and control:user:* from; not
# Django's own VALKEY_URL (broker and caches). Empty keeps the mapping in process
# memory, which only tests and laptops want.
FRONT_VALKEY_URL = env("FRONT_VALKEY_URL", default="")
CONTROL_MAPPING_REWARM_INTERVAL_SECONDS = env.int(
    "CONTROL_MAPPING_REWARM_INTERVAL_SECONDS", default=10 * 60
)
LAYOUT_CACHE_TTL_SECONDS = env.int("LAYOUT_CACHE_TTL_SECONDS", default=24 * 60 * 60)
LAYOUT_MEMORY_CACHE_MAX_ENTRIES = env.int(
    "LAYOUT_MEMORY_CACHE_MAX_ENTRIES", default=1024
)
LAYOUT_SUBPROCESS_TIMEOUT_SECONDS = env.float(
    "LAYOUT_SUBPROCESS_TIMEOUT_SECONDS", default=8.0
)
LAYOUT_MAX_OUTPUT_BYTES = env.int("LAYOUT_MAX_OUTPUT_BYTES", default=4 * 1024 * 1024)
RENDER_SUBPROCESS_TIMEOUT_SECONDS = env.float(
    "RENDER_SUBPROCESS_TIMEOUT_SECONDS", default=12.0
)
RENDER_CPU_SECONDS = env.int("RENDER_CPU_SECONDS", default=10)
RENDER_MEMORY_BYTES = env.int("RENDER_MEMORY_BYTES", default=2 * 1024 * 1024 * 1024)
RENDER_MAX_SOURCE_BYTES = env.int("RENDER_MAX_SOURCE_BYTES", default=256 * 1024)
RENDER_OUTPUT_MAX_BYTES = env.int("RENDER_OUTPUT_MAX_BYTES", default=16 * 1024 * 1024)
RENDER_GRAPHVIZ_BIN_DIR = env("RENDER_GRAPHVIZ_BIN_DIR", default="")
PLANTUML_JAR_PATH = env("PLANTUML_JAR_PATH", default="/opt/plantuml/plantuml.jar")
PLANTUML_VERSION = env("PLANTUML_VERSION", default="1.2026.6")
PLANTUML_SHA256 = env(
    "PLANTUML_SHA256",
    default="89948f14c93756c7a3fb7b69078ff37e8489fd79dd430c582b931e2f65358690",
)
PLANTUML_SECURITY_PROFILE = env("PLANTUML_SECURITY_PROFILE", default="SANDBOX")

# Celery
CELERY_BROKER_URL = VALKEY_URL or "memory://"
CELERY_RESULT_BACKEND = "cache+memory://" if not VALKEY_URL else VALKEY_URL
CELERY_TASK_ALWAYS_EAGER = env.bool("CELERY_TASK_ALWAYS_EAGER", default=False)
CELERY_TASK_EAGER_PROPAGATES = True
CELERY_TASK_ROUTES = {
    "apps.orchestration.tasks.run_r_*": {"queue": "offload.r"},
    "apps.orchestration.tasks.run_offload_r": {"queue": "offload.r"},
    "theorem_control.rl.tasks.run_eval": {"queue": "rl"},
    "theorem_control.rl.tasks.run_prime_rl_training": {"queue": "rl"},
}
CELERY_TASK_DEFAULT_QUEUE = "celery"
COMPETENCE_STALE_AFTER_SECONDS = env.int(
    "COMPETENCE_STALE_AFTER_SECONDS", default=15 * 60
)
COMPETENCE_SWEEP_BATCH_SIZE = env.int("COMPETENCE_SWEEP_BATCH_SIZE", default=100)
COMPETENCE_SWEEP_INTERVAL_SECONDS = env.int(
    "COMPETENCE_SWEEP_INTERVAL_SECONDS", default=60 * 60
)
CELERY_BEAT_SCHEDULE = {
    "offload-dispatch": {
        "task": "apps.orchestration.tasks.sweep_offload_dispatch",
        "schedule": 30.0,
    },
    "offload-publication-recovery": {
        "task": "apps.orchestration.tasks.sweep_offload_publications",
        "schedule": 30.0,
    },
    "scientific-pod-recovery": {
        "task": "apps.orchestration.tasks.sweep_scientific_pods",
        "schedule": 30.0,
    },
    "scientific-serverless-recovery": {
        "task": "apps.orchestration.tasks.sweep_scientific_serverless",
        "schedule": 30.0,
    },
    "document-extraction-sweep": {
        "task": "apps.extraction.document_tasks.sweep_document_jobs",
        "schedule": EXTRACTION_SWEEP_INTERVAL_SECONDS,
    },
    "competence-sleep-cycle": {
        "task": "apps.competence.tasks.sweep_competence_jobs",
        "schedule": COMPETENCE_SWEEP_INTERVAL_SECONDS,
    },
    "extraction-reconciliation": {
        "task": "apps.extraction.tasks.sweep_extraction_jobs",
        "schedule": EXTRACTION_SWEEP_INTERVAL_SECONDS,
    },
    "stranded-store-provisioning": {
        "task": "apps.tenancy.tasks.sweep_stranded_store_provisioning",
        "schedule": STORE_PROVISION_SWEEP_INTERVAL_SECONDS,
    },
    "workos-events-sync": {
        "task": "apps.identity.tasks.sync_workos_events",
        "schedule": WORKOS_EVENTS_SYNC_INTERVAL_SECONDS,
    },
    "control-mapping-rewarm": {
        "task": "apps.identity.tasks.rewarm_control_mapping",
        "schedule": CONTROL_MAPPING_REWARM_INTERVAL_SECONDS,
    },
}
# R queue note: workers consuming `offload.r` must pin R + renv; agent name is "R".
CELERY_R_QUEUE = "offload.r"
CELERY_R_AGENT_NAME = "R"

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "handlers": {"console": {"class": "logging.StreamHandler"}},
    "root": {"handlers": ["console"], "level": "INFO"},
}
