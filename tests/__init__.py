"""Test package. Importing it strips the host's environment, before conftest or any app module reads it.

Hermetic runs: what the shell around pytest exports (run.sh, the production unit, a Pi session, the factory engine)
must not reach config or the scripts the tests start, e.g. GIGACHAD_BASE_DIR pointing at real data.
POSTGRES_TEST_DATABASE_URL is the one input the suite takes. The developer's machine file stays unseen: a test that needs
one sets GIGACHAD_MACHINE_FILE to its own. genai-host's address is a closed port, so a request without a stub is refused
instead of reaching the development instance: a test that serves one sets GIGACHAD_GENAI_HOST_URL to its own.
"""

import os

_HOST_PREFIXES = ("GIGACHAD_", "PI_", "GENAI_HOST_", "POSTGRES_PASSWORD_", "AGENT_SANDBOX_", "FACTORY_")
_HOST_VARIABLES = ("MINERU_SERVER_URL", "OLLAMA_BASE_URL", "OPENAI_API_KEY", "BRAVE_API_KEY", "JUPYTER_PATH", "VIRTUAL_ENV")

for _name in [name for name in os.environ if name.startswith(_HOST_PREFIXES) or name in _HOST_VARIABLES]:
    del os.environ[_name]
os.environ["GIGACHAD_MACHINE_FILE"] = "/nonexistent/machine.yaml"
os.environ["GIGACHAD_GENAI_HOST_URL"] = "http://127.0.0.1:1"
