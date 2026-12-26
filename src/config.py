# Backend settings read from the environment: storage roots, CORS origins, production checks, the session sweep,
# a preview's own threads, the home folders shared with other programs (Pi's agent folder, the memory store).
# Invariants: CORS_ORIGINS is the owner's list, to which run-backend.sh adds production's own tailnet origin. The origins
# of the app are always trusted, unlisted: no web page can send them, so only the app can, and access to the host stays
# Tailscale-only.

import os
from pathlib import Path

# All mutable application data belongs to the backend's storage root.
# ponytail: one shared workspace for now; user-specific roots can come later.
REMOTE_ROOT = Path(os.environ.get("GIGACHAD_BASE_DIR", "~/Nextcloud/linux")).expanduser()
DOCUMENTS = REMOTE_ROOT / "Documents"
# File-first workbench documents (Markdown, LaTeX) and the Pi session directory of each kind, `lib.content.workbench`.
WORKBENCH = REMOTE_ROOT / "workbench"
# Shipped prompt and template sources (`templates/`).
TEMPLATES = Path(__file__).resolve().parents[1] / "templates"

# Browser origins allowed to call the API. Defaults to the wildcard; server deployments narrow it.
CORS_ORIGINS = [origin.strip() for origin in os.environ.get("GIGACHAD_CORS_ORIGINS", "*").split(",") if origin.strip()]


def state_dir() -> Path:
    """Gigachad's state directory under `XDG_STATE_HOME`, resolved on every call."""
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "gigachad-bot"


def pi_agent_dir() -> Path:
    """Pi's agent folder, `PI_CODING_AGENT_DIR` or `~/.pi/agent`, resolved on every call."""
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or "~/.pi/agent").expanduser()


def memory_store_root() -> Path:
    """The memory store's folder, `MEMORY_STORE_ROOT` or `~/.pi/memory_store`, resolved on every call."""
    return Path(os.environ.get("MEMORY_STORE_ROOT") or "~/.pi/memory_store").expanduser()


def is_production() -> bool:
    """Whether this process runs as the production deployment."""
    return os.environ.get("GIGACHAD_ENV") == "production"


def is_development() -> bool:
    """Whether this process runs as a local development checkout."""
    return os.environ.get("GIGACHAD_ENV") == "development"


def session_owner_login() -> str | None:
    """The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty."""
    return os.environ.get("GIGACHAD_SESSION_OWNER_LOGIN") or None


def allowed_logins() -> frozenset[str]:
    """The Tailscale logins without host access that may use the app, in lower case; empty when unset."""
    logins = os.environ.get("GIGACHAD_ALLOWED_LOGINS", "").split(",")
    return frozenset(login.strip().lower() for login in logins if login.strip())


# Tells the factory CLI that a preview calls it, and which variables are the preview's own (agent-factory's AGENTS.md,
# "Calls from a sandbox"). Set by `lib.previews.preview_runtime` for every preview.
FACTORY_SANDBOX_VARIABLE = "FACTORY_SANDBOX_ENV"


def is_preview() -> bool:
    """Whether this backend runs in a preview, beside the instance that owns the real state."""
    return FACTORY_SANDBOX_VARIABLE in os.environ


def own_threads_file() -> Path | None:
    """The JSON list of the threads a preview may change, written by genai-host; None when threads are not restricted."""
    path = os.environ.get("GIGACHAD_OWN_THREADS_FILE")
    return Path(path) if path else None


# Origins of the app's pages (Tauri): Linux, then Windows and Android. Safe to trust in every configuration: no web page can send
# them, so only the app can, and access to the host stays Tailscale-only. The second needs its https: no certificate authority
# signs a `.localhost` name, while any program on the user's machine could serve http://tauri.localhost.
APP_ORIGINS = ("tauri://localhost", "https://tauri.localhost")


def is_cors_unsafe_for_production() -> bool:
    """Whether production would let any web page call the API: identity comes from the tailnet, not a cookie."""
    return is_production() and (not CORS_ORIGINS or "*" in CORS_ORIGINS)


# --- Model configuration ---
# The user-editable defaults in `model-defaults.yaml` name the helper models (small, vision). Chats, new threads and
# the sandbox run on the user's most recently used model, the `last_model` user setting (`lib/storage/user_settings.py`).
# Nothing here may name a production model.
# A model is a stored selector `<provider>/<model>`, answered by genai-host's gateway (`lib/model_access/completions.py`).
MODEL_DEFAULT_KEYS = ("small_model", "vision_model")
# Every test runs against this model, and it seeds a store that has no defaults yet.
TEST_MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# External MinerU server (`mineru-kit api-server`). When unset, the backend parses
# locally, one MinerU process per PDF.
MINERU_SERVER_URL = os.environ.get("MINERU_SERVER_URL")
