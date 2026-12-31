"""Keeps the host's environment from the tests: importing this package strips it before any app module reads it.

The suite takes one input, POSTGRES_TEST_DATABASE_URL. A test that needs a machine file or a genai-host sets the variable below.
The state home, Pi agent folder and memory store cannot be written, so factory records cannot either: whoever writes them
sets a scratch folder after the import. A process started by a running test keeps the folders it got.
"""

import os

_HOST_PREFIXES = ("GIGACHAD_", "PI_", "GENAI_HOST_", "POSTGRES_PASSWORD_", "AGENT_SANDBOX_", "FACTORY_")
_HOST_VARIABLES = ("MINERU_SERVER_URL", "OLLAMA_BASE_URL", "OPENAI_API_KEY", "BRAVE_API_KEY", "JUPYTER_PATH", "VIRTUAL_ENV")
# Unset, each falls back to a folder of the owner. The factory records lie in the state home.
_OWNER_FOLDER_VARIABLES = ("XDG_STATE_HOME", "PI_CODING_AGENT_DIR", "MEMORY_STORE_ROOT")
# Spawned by a test, a process imports this package again and must keep that test's scratch folders.
_IS_STARTED_BY_TEST = "PYTEST_CURRENT_TEST" in os.environ

for _name in [name for name in os.environ if name.startswith(_HOST_PREFIXES) or name in _HOST_VARIABLES]:
    if _name not in _OWNER_FOLDER_VARIABLES:
        del os.environ[_name]
for _name in _OWNER_FOLDER_VARIABLES:
    if not (_IS_STARTED_BY_TEST and _name in os.environ):
        # Nothing can be created below a device file, not even by root.
        os.environ[_name] = f"/dev/null/{_name}"
os.environ["GIGACHAD_MACHINE_FILE"] = "/nonexistent/machine.yaml"
# A closed port: a request without a stub is refused instead of reaching the development instance.
os.environ["GIGACHAD_GENAI_HOST_URL"] = "http://127.0.0.1:1"
