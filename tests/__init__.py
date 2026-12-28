"""Keeps the host's environment from the tests: importing this package strips it before any app module reads it.

The suite takes one input, POSTGRES_TEST_DATABASE_URL. A test that needs a machine file or a genai-host sets the variable below.
"""

import os

_HOST_PREFIXES = ("GIGACHAD_", "PI_", "GENAI_HOST_", "POSTGRES_PASSWORD_", "AGENT_SANDBOX_", "FACTORY_")
_HOST_VARIABLES = ("MINERU_SERVER_URL", "OLLAMA_BASE_URL", "OPENAI_API_KEY", "BRAVE_API_KEY", "JUPYTER_PATH", "VIRTUAL_ENV")

for _name in [name for name in os.environ if name.startswith(_HOST_PREFIXES) or name in _HOST_VARIABLES]:
    del os.environ[_name]
os.environ["GIGACHAD_MACHINE_FILE"] = "/nonexistent/machine.yaml"
# A closed port: a request without a stub is refused instead of reaching the development instance.
os.environ["GIGACHAD_GENAI_HOST_URL"] = "http://127.0.0.1:1"
