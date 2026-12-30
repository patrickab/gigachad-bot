# Backend settings, read from the environment: storage roots, allowed origins, deployment kind and shared home folders.

import os
from pathlib import Path
import re

DATA_ROOT = Path(os.environ.get("GIGACHAD_BASE_DIR", "~/Nextcloud/linux")).expanduser()
DOCUMENTS = DATA_ROOT / "Documents"
WORKBENCH = DATA_ROOT / "workbench"
TEMPLATES = Path(__file__).resolve().parents[1] / "templates"

CORS_ORIGINS = [origin.strip() for origin in os.environ.get("GIGACHAD_CORS_ORIGINS", "*").split(",") if origin.strip()]


def state_dir() -> Path:
    return Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "gigachad-bot"


def pi_agent_dir() -> Path:
    return Path(os.environ.get("PI_CODING_AGENT_DIR") or "~/.pi/agent").expanduser()


# What harness-bridge appends to the user's agent folder for the private one of an agent session, which holds no
# engine, packages or sessions.
_SESSION_AGENT_FOLDER = re.compile(r"/harness-bridge/launch/[^/]+/agent/?$")


def user_pi_agent_dir() -> Path:
    """The user's own agent folder, also for a process that an agent session started."""
    return Path(_SESSION_AGENT_FOLDER.sub("", str(pi_agent_dir())))


def memory_store_root() -> Path:
    return Path(os.environ.get("MEMORY_STORE_ROOT") or "~/.pi/memory_store").expanduser()


def is_production() -> bool:
    return os.environ.get("GIGACHAD_ENV") == "production"


def is_development() -> bool:
    return os.environ.get("GIGACHAD_ENV") == "development"


def session_owner_login() -> str | None:
    """The `users.tailscale_login` whose user the session sweep adopts for; None when unset or empty."""
    return os.environ.get("GIGACHAD_SESSION_OWNER_LOGIN") or None


def allowed_logins() -> frozenset[str]:
    """The Tailscale logins without host access that may use the app, in lower case; empty when unset."""
    logins = os.environ.get("GIGACHAD_ALLOWED_LOGINS", "").split(",")
    return frozenset(login.strip().lower() for login in logins if login.strip())


# Set for every preview: tells the factory CLI that a preview calls it, and which variables are the preview's own.
FACTORY_SANDBOX_VARIABLE = "FACTORY_SANDBOX_ENV"


def is_preview() -> bool:
    return FACTORY_SANDBOX_VARIABLE in os.environ


def own_threads_file() -> Path | None:
    """The JSON list of the threads a preview may change, None when threads are not restricted."""
    path = os.environ.get("GIGACHAD_OWN_THREADS_FILE")
    return Path(path) if path else None


# Always trusted, as no web page can send them and access to the host stays Tailscale-only.
# Keep the https: no web page gets a certificate for `.localhost`, but any local program could serve http://tauri.localhost.
APP_ORIGINS = ("tauri://localhost", "https://tauri.localhost")


def is_cors_unsafe_for_production() -> bool:
    # Identity comes from the tailnet, not a cookie, so any allowed web page acts as the user.
    return is_production() and (not CORS_ORIGINS or "*" in CORS_ORIGINS)


# The helper models of the user-editable `model-defaults.yaml`. Nothing here may name a production model.
MODEL_DEFAULT_KEYS = ("small_model", "vision_model")
# Every test runs against this model, and it seeds a store that has no defaults yet.
TEST_MODEL = "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free"

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

# External MinerU server (`mineru-kit api-server`). When unset, the backend parses
# locally, one MinerU process per PDF.
MINERU_SERVER_URL = os.environ.get("MINERU_SERVER_URL")
