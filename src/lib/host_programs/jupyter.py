"""Jupyter notebooks on the host: a private Jupyter Server, its kernelspecs, one kernel per notebook and the browser's proxy to it."""

from __future__ import annotations

import asyncio
import atexit
import contextlib
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import TYPE_CHECKING
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel

from lib.foundation.atomic_write import write_atomically
from lib.foundation.process_owner import owned_environment, user_program_environment
from lib.foundation.upstream import (
    UpstreamContractError,
    UpstreamRequestFailed,
    UpstreamUnavailable,
    forwardable_headers,
    unreachable,
    validate_answer,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterable, Sequence

    from websockets.asyncio.client import ClientConnection
    from websockets.typing import Subprotocol

log = logging.getLogger(__name__)

BASE_URL = "/api/jupyter/server/"
APP_KERNELSPEC = "python3"
_VENV_PREFIX = "venv-"
_SERVER_START_SECONDS = 40
_SERVER_STOP_SECONDS = 10
_REQUEST_SECONDS = 10
_IPYKERNEL_INSTALL_SECONDS = 180
_LOG_TAIL_BYTES = 2000
# Idle kernels without a connected browser tab are shut down; until then a reload reattaches
_KERNEL_CULL_IDLE_SECONDS = 2 * 60 * 60
_KERNEL_CULL_INTERVAL_SECONDS = 60

# Ends the server with its parent even after `kill -9`, and kernels with the server (ipykernel misses one dying during its start).
# SIGINT is ignored until ipykernel handles it: one landing during its native imports segfaults the kernel.
# The token arrives on stdin because kernels inherit the environment, and `/proc/<pid>/environ` and argv are readable.
_BOOTSTRAP = """
import os, signal, sys, tempfile, threading, time
parent, grace = int(sys.argv[1]), float(sys.argv[2])
server = os.getpid()
token = sys.stdin.readline().strip()
def stop_with_parent():
    while os.getppid() == parent:
        time.sleep(2)
    os.kill(server, signal.SIGTERM)
    time.sleep(grace)
    os._exit(1)
threading.Thread(target=stop_with_parent, daemon=True).start()
tempfile.tempdir = os.environ["JUPYTER_RUNTIME_DIR"]  # jupyter_core never removes the config folder it makes there
if sys.platform == "linux":
    import ctypes
    from jupyter_client.provisioning import local_provisioner
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    def die_with_server():
        prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG, kept across exec
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # kept across exec, until ipykernel sets its own handlers
        if os.getppid() != server:
            os._exit(1)
    launch = local_provisioner.launch_kernel
    local_provisioner.launch_kernel = lambda cmd, **kwargs: launch(cmd, preexec_fn=die_with_server, **kwargs)
from jupyter_server.serverapp import ServerApp
from traitlets.config import Config
config = Config()
config.IdentityProvider.token = token
ServerApp.launch_instance(sys.argv[3:], config=config)
"""

# Security boundary: all the browser may reach upstream
_PROXIED_PATH = re.compile(
    r"api/(?:kernels|kernelspecs|sessions|events)(?:/[^/]+)*|api/(?:status|me)|kernelspecs/[^/]+/[^/]+",
)
_READ_METHODS = frozenset({"GET", "HEAD"})
# Security boundary: all the browser may change. It must not start kernels (no `POST api/kernels`)
_WRITE_PATHS = (
    (re.compile(r"api/kernels/[^/]+"), frozenset({"DELETE"})),
    (re.compile(r"api/kernels/[^/]+/(?:restart|interrupt)"), frozenset({"POST"})),
    (re.compile(r"api/sessions"), frozenset({"POST"})),
    (re.compile(r"api/sessions/[^/]+"), frozenset({"PATCH", "DELETE"})),
)
_SESSION_KEYS = frozenset({"id", "path", "name", "type", "kernel"})
_SESSION_KERNEL_KEYS = frozenset({"id", "name"})
# The browser's own credentials must not reach the server
_DROPPED_QUERY = frozenset({"token", "_xsrf"})
_DROPPED_REQUEST_HEADERS = frozenset({
    "host", "origin", "referer", "cookie", "authorization", "x-xsrftoken", "content-length", "accept-encoding",
    "x-device-id", "tailscale-user-login", "tailscale-app-capabilities",
})  # fmt: skip


class KernelSpecInfo(BaseModel):
    name: str
    display_name: str
    language: str
    needs_ipykernel: bool


class KernelSpecList(BaseModel):
    default: str
    specs: list[KernelSpecInfo]


class KernelRef(BaseModel):
    kernel_id: str
    name: str


class _UpstreamSpecBody(BaseModel):
    display_name: str
    language: str = ""


class _UpstreamSpec(BaseModel):
    name: str
    spec: _UpstreamSpecBody


class _UpstreamSpecs(BaseModel):
    default: str = ""
    kernelspecs: dict[str, _UpstreamSpec]


class _UpstreamKernel(BaseModel):
    id: str
    name: str


@dataclass(frozen=True)
class _Venv:
    directory: Path
    spec: KernelSpecInfo

    @property
    def python(self) -> Path:
        return self.directory / "bin" / "python"


@dataclass(frozen=True)
class _Server:
    process: subprocess.Popen
    port: int
    token: str
    client: httpx.Client
    scratch: tempfile.TemporaryDirectory

    @property
    def http_base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"token {self.token}"}


def jupyter_home() -> Path:
    """The server's folder, `GIGACHAD_JUPYTER_HOME` or below `~/.local/share/gigachad-bot`."""
    override = os.environ.get("GIGACHAD_JUPYTER_HOME")
    return Path(override) if override else Path.home() / ".local" / "share" / "gigachad-bot" / "jupyter"


def notebook_path(path: str) -> Path:
    """Resolve *path*, a 404 `UpstreamRequestFailed` unless it is an absolute `.ipynb` path."""
    if not os.path.isabs(path):
        raise UpstreamRequestFailed(404, f"Not an absolute notebook path: {path}")
    resolved = Path(path).resolve()
    if resolved.suffix != ".ipynb":
        raise UpstreamRequestFailed(404, f"Not an absolute notebook path: {path}")
    return resolved


def is_proxied_path(path: str) -> bool:
    """Whether the browser may reach the decoded upstream *path* below the server's base URL."""
    if any(character in path for character in "%\\\x00") or any(segment in {"", ".", ".."} for segment in path.split("/")):
        return False
    return _PROXIED_PATH.fullmatch(path) is not None


def _upstream_target(path: str, query: Iterable[tuple[str, str]]) -> str:
    kept = [(name, value) for name, value in query if name not in _DROPPED_QUERY]
    return f"{BASE_URL}{quote(path, safe='/')}" + (f"?{urlencode(kept)}" if kept else "")


def allows_method(method: str, path: str) -> bool:
    """Whether the browser may send *method* to a proxied *path*: reads anywhere, changes only where listed."""
    return method in _READ_METHODS or any(method in methods and pattern.fullmatch(path) for pattern, methods in _WRITE_PATHS)


def browser_request_headers(headers: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Drop hop-by-hop fields and the browser's credentials from its request *headers*."""
    return forwardable_headers(headers, _DROPPED_REQUEST_HEADERS)


def drops_response_header(name: str) -> bool:
    """Whether the proxy withholds the server's response header *name* (lowercase) from the browser."""
    return name == "set-cookie" or name.startswith("access-control-")


def _short_hash(directory: Path) -> str:
    return hashlib.sha256(str(directory).encode()).hexdigest()[:8]


def _find_venvs(notebook: Path) -> list[_Venv]:
    """The `.venv` of the notebook's folder and of each ancestor up to `$HOME`, nearest first."""
    home = Path.home().resolve()
    folders = [notebook.parent]
    if folders[0].is_relative_to(home):
        folders += [parent for parent in folders[0].parents if parent.is_relative_to(home)]
    venvs = []
    for folder in folders:
        directory = folder / ".venv"
        if (directory / "bin" / "python").exists():
            directory = directory.resolve()
            spec = KernelSpecInfo(
                name=f"{_VENV_PREFIX}{_short_hash(directory)}",
                display_name=f"{folder.name}/.venv",
                language="python",
                needs_ipykernel=False,
            )
            venvs.append(_Venv(directory, spec))
    return venvs


def _has_ipykernel(venv: Path) -> bool:
    # Looked up as a file: listing kernelspecs must not run a venv's python
    return next(venv.glob("lib*/python*/site-packages/ipykernel/__init__.py"), None) is not None


def _notebook_kernelspec(notebook: Path) -> str | None:
    """The kernelspec name saved in the notebook, None when unreadable or missing."""
    try:
        name = json.loads(notebook.read_text(encoding="utf-8"))["metadata"]["kernelspec"]["name"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return name if isinstance(name, str) else None


class JupyterHost:
    """The Jupyter Server and the kernels of the notebooks, safe to call from any thread."""

    def __init__(self, home: Path | None = None) -> None:
        self._home = home
        self._server: _Server | None = None
        self._server_lock = threading.RLock()
        self._state_lock = threading.Lock()
        self._kernels: dict[str, KernelRef] = {}
        self._notebook_locks: dict[str, threading.Lock] = {}
        self._async_client: httpx.AsyncClient | None = None

    @property
    def home(self) -> Path:
        return self._home or jupyter_home()

    def ensure_running(self) -> _Server:
        """The running server, started when there is none; a dead one's kernels are forgotten."""
        with self._server_lock:
            if self._server is not None and self._server.process.poll() is None:
                return self._server
            self._drop_server()
            self._server = self._start_server()
            return self._server

    def _drop_server(self) -> None:
        server, self._server = self._server, None
        with self._state_lock:
            self._kernels.clear()
        if server is not None:
            server.client.close()
            self._terminate(server.process)
            server.scratch.cleanup()

    def _start_server(self) -> _Server:
        home = self.home
        home.mkdir(mode=0o700, parents=True, exist_ok=True)
        home.chmod(0o700)
        (home / "data" / "kernels").mkdir(parents=True, exist_ok=True)
        scratch = tempfile.TemporaryDirectory(prefix="gigachad-jupyter-")
        runtime = Path(scratch.name)
        token = secrets.token_urlsafe(32)
        jupyter_path = os.pathsep.join(filter(None, [str(home / "data"), os.environ.get("JUPYTER_PATH")]))
        environment = owned_environment({
            **user_program_environment(),
            "JUPYTER_RUNTIME_DIR": str(runtime),
            "JUPYTER_PATH": jupyter_path,
            "JUPYTER_NO_CONFIG": "1",
        })  # fmt: skip
        arguments = [
            "--no-browser", "--ServerApp.ip=127.0.0.1", "--ServerApp.port=0", "--ServerApp.port_retries=0",
            f"--ServerApp.base_url={BASE_URL}", "--ServerApp.root_dir=/", "--ServerApp.terminals_enabled=False",
            f"--MappingKernelManager.cull_idle_timeout={_KERNEL_CULL_IDLE_SECONDS}",
            f"--MappingKernelManager.cull_interval={_KERNEL_CULL_INTERVAL_SECONDS}", "--MappingKernelManager.cull_connected=False",
        ]  # fmt: skip
        log_descriptor = os.open(home / "server.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(log_descriptor, 0o600)
        log_file = os.fdopen(log_descriptor, "wb")
        try:
            process = subprocess.Popen(  # noqa: S603
                [sys.executable, "-c", _BOOTSTRAP, str(os.getpid()), str(_SERVER_STOP_SECONDS), *arguments],
                env=environment,
                stdin=subprocess.PIPE,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            scratch.cleanup()
            raise UpstreamUnavailable(f"Jupyter server could not start: {exc}") from exc
        finally:
            log_file.close()
        try:
            with contextlib.suppress(OSError):  # a server that died already is reported by the wait below
                process.stdin.write(f"{token}\n".encode())
                process.stdin.close()
            port = self._wait_for_port(process, runtime)
            client = httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"token {token}"}, trust_env=False,
                                  timeout=_REQUEST_SECONDS)  # fmt: skip
            self._wait_until_serving(process, client)
        except BaseException:
            self._terminate(process)
            scratch.cleanup()
            raise
        return _Server(process, port, token, client, scratch)

    def _log_tail(self) -> str:
        try:
            return (self.home / "server.log").read_bytes()[-_LOG_TAIL_BYTES:].decode(errors="replace")
        except OSError:
            return ""

    def _wait_for_port(self, process: subprocess.Popen, runtime: Path) -> int:
        info = runtime / f"jpserver-{process.pid}.json"
        deadline = time.monotonic() + _SERVER_START_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise UpstreamUnavailable(f"Jupyter server exited with {process.returncode}:\n{self._log_tail()}")
            try:
                port = int(json.loads(info.read_text())["port"])
            except (OSError, ValueError, KeyError):
                time.sleep(0.1)
                continue
            # The info file holds the token, and kernels could read it
            for leftover in runtime.glob(f"jpserver-{process.pid}*"):
                leftover.unlink(missing_ok=True)
            return port
        raise UpstreamUnavailable(f"Jupyter server did not start within {_SERVER_START_SECONDS} s:\n{self._log_tail()}")

    def _wait_until_serving(self, process: subprocess.Popen, client: httpx.Client) -> None:
        deadline = time.monotonic() + _SERVER_START_SECONDS
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise UpstreamUnavailable(f"Jupyter server exited with {process.returncode}:\n{self._log_tail()}")
            try:
                if client.get(f"{BASE_URL}api/status").status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        raise UpstreamUnavailable(f"Jupyter server does not answer:\n{self._log_tail()}")

    @staticmethod
    def _terminate(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(_SERVER_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def stop(self) -> None:
        """Stop the server and every kernel."""
        with self._server_lock:
            self._drop_server()

    async def aclose(self) -> None:
        client, self._async_client = self._async_client, None
        if client is not None:
            await client.aclose()

    def _call(self, method: str, path: str, **kwargs: object) -> httpx.Response:
        server = self.ensure_running()
        with unreachable("Jupyter server"):
            return server.client.request(method, f"{BASE_URL}{path}", **kwargs)

    @staticmethod
    def _parse[T: BaseModel](model: type[T], response: httpx.Response) -> T:
        return validate_answer(model, response.content, label="Jupyter server", path=response.request.url.path)

    def _discovered_specs(self) -> _UpstreamSpecs:
        response = self._call("GET", "api/kernelspecs")
        if response.status_code != 200:
            raise UpstreamContractError(f"Jupyter server answered {response.status_code} to the kernelspec list")
        return self._parse(_UpstreamSpecs, response)

    def _write_venv_spec(self, venv: _Venv) -> None:
        directory = self.home / "data" / "kernels" / venv.spec.name
        directory.mkdir(parents=True, exist_ok=True)
        path = os.pathsep.join([str(venv.directory / "bin"), user_program_environment().get("PATH", "")])
        spec = {
            "argv": [str(venv.python), "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": venv.spec.display_name,
            "language": "python",
            "env": {"VIRTUAL_ENV": str(venv.directory), "PATH": path},
            "metadata": {"debugger": True},
        }
        text = json.dumps(spec, indent=1) + "\n"
        file = directory / "kernel.json"
        if not file.exists() or file.read_text() != text:
            write_atomically(file, text.encode())

    def _venv_specs(self, notebook: Path) -> tuple[list[_Venv], list[KernelSpecInfo]]:
        venvs = _find_venvs(notebook)
        specs = []
        for venv in venvs:
            self._write_venv_spec(venv)
            specs.append(venv.spec.model_copy(update={"needs_ipykernel": not _has_ipykernel(venv.directory)}))
        return venvs, specs

    def kernelspecs(self, path: str) -> KernelSpecList:
        """The kernelspecs for the notebook at *path*, including its folders' `.venv`s, and its default."""
        notebook = notebook_path(path)
        if not notebook.parent.is_dir():
            raise UpstreamRequestFailed(404, f"Folder not found: {notebook.parent}")
        _, venv_specs = self._venv_specs(notebook)
        discovered = self._discovered_specs()
        managed = {entry.name for entry in (self.home / "data" / "kernels").iterdir()}
        specs = [
            KernelSpecInfo(name=name, display_name=item.spec.display_name, language=item.spec.language, needs_ipykernel=False)
            for name, item in discovered.kernelspecs.items()
            if name not in managed
        ]
        names = {spec.name for spec in specs} | {spec.name for spec in venv_specs}
        app_default = APP_KERNELSPEC if APP_KERNELSPEC in names else discovered.default
        chosen = _notebook_kernelspec(notebook)
        default = chosen if chosen in names else venv_specs[0].name if venv_specs else app_default
        return KernelSpecList(default=default, specs=[*venv_specs, *specs])

    def _notebook_lock(self, key: str) -> threading.Lock:
        with self._state_lock:
            return self._notebook_locks.setdefault(key, threading.Lock())

    def _is_running(self, kernel: KernelRef) -> bool:
        response = self._call("GET", f"api/kernels/{quote(kernel.kernel_id, safe='')}")
        return response.status_code == 200 and self._parse(_UpstreamKernel, response).id == kernel.kernel_id

    def _shutdown_upstream(self, kernel: KernelRef) -> None:
        with self._server_lock:
            server = self._server
        if server is None or server.process.poll() is not None:
            return
        try:
            server.client.delete(f"{BASE_URL}api/kernels/{quote(kernel.kernel_id, safe='')}")
        except httpx.HTTPError as exc:
            log.warning("Could not shut down kernel %s: %s", kernel.kernel_id, exc)

    def _install_ipykernel(self, venv: _Venv) -> None:
        uv = shutil.which("uv")
        if uv is None:
            raise UpstreamRequestFailed(502, "ipykernel is missing in the environment and `uv` is not installed to add it")
        installing = f"Installing ipykernel into {venv.directory}"
        try:
            result = subprocess.run(  # noqa: S603
                [uv, "pip", "install", "--python", str(venv.python), "ipykernel"],
                capture_output=True, text=True, timeout=_IPYKERNEL_INSTALL_SECONDS, check=False,
            )  # fmt: skip
        except subprocess.TimeoutExpired as exc:
            raise UpstreamRequestFailed(502, f"{installing} took longer than {_IPYKERNEL_INSTALL_SECONDS} s") from exc
        except OSError as exc:
            raise UpstreamRequestFailed(502, f"{installing} failed: {exc}") from exc
        if result.returncode != 0:
            raise UpstreamRequestFailed(502, f"{installing} failed: {result.stderr.strip()[-_LOG_TAIL_BYTES:]}")

    def start_kernel(self, path: str, name: str, directory: str) -> KernelRef:
        """Return the notebook's running kernel of kernelspec *name*, else start one in *directory*, replacing any other.

        Installs `ipykernel` into a `.venv` that lacks it.
        """
        notebook = notebook_path(path)
        listed = self.kernelspecs(str(notebook))
        if name not in {spec.name for spec in listed.specs}:
            raise UpstreamRequestFailed(404, f"Unknown kernelspec: {name}")
        key = str(notebook)
        with self._notebook_lock(key):
            with self._state_lock:
                current = self._kernels.get(key)
            if current is not None:
                if current.name == name and self._is_running(current):
                    return current
                self._shutdown_upstream(current)
                with self._state_lock:
                    self._kernels.pop(key, None)
            venv = next((venv for venv in _find_venvs(notebook) if venv.spec.name == name), None)
            if venv is not None and not _has_ipykernel(venv.directory):
                self._install_ipykernel(venv)
            cwd = Path(directory).resolve().relative_to("/")
            response = self._call("POST", "api/kernels", json={"name": name, "path": str(cwd)})
            if response.status_code != 201:
                raise UpstreamContractError(
                    f"Jupyter server answered {response.status_code} to the kernel start: {response.text[:300]}"
                )
            upstream = self._parse(_UpstreamKernel, response)
            kernel = KernelRef(kernel_id=upstream.id, name=upstream.name)
            with self._state_lock:
                self._kernels[key] = kernel
            return kernel

    def shutdown_kernel(self, path: str) -> None:
        """Shut down the notebook's kernel, if it has one."""
        self.shutdown_kernels_under(str(notebook_path(path)))

    def shutdown_kernels_under(self, path: str) -> None:
        """Shut down the kernels of the notebook at *path*, or of all notebooks below that folder."""
        for kernel in self._take_kernels(path):
            self._shutdown_upstream(kernel)

    def _take_kernels(self, path: str) -> list[KernelRef]:
        prefix = str(Path(path).resolve())
        with self._state_lock:
            keys = [key for key in self._kernels if key == prefix or key.startswith(f"{prefix}/")]
            return [self._kernels.pop(key) for key in keys]

    def move_kernel(self, old: str, new: str) -> None:
        """Keep a renamed notebook's kernel under its new path."""
        source, target = str(Path(old).resolve()), str(Path(new).resolve())
        with self._state_lock:
            if source in self._kernels:
                self._kernels[target] = self._kernels.pop(source)

    def check_session(self, method: str, body: bytes) -> None:
        """Refuse a browser's session request that would start a kernel or bind one this host did not start."""
        try:
            model = json.loads(body)
        except ValueError as exc:
            raise UpstreamRequestFailed(400, "The session request is not JSON") from exc
        if not isinstance(model, dict) or not model.keys() <= _SESSION_KEYS:
            raise UpstreamRequestFailed(400, "The session request has fields a session does not take")
        path = model.get("path")
        if path is not None and (not isinstance(path, str) or path.startswith("/") or ".." in path.split("/") or "\x00" in path):
            raise UpstreamRequestFailed(400, "The session path is not a relative path")
        kernel = model.get("kernel")
        if kernel is None and method == "POST":
            raise UpstreamRequestFailed(403, "A session needs the kernel of its notebook, start it with POST /api/jupyter/kernel")
        if kernel is not None and not self._runs_kernel(kernel):
            raise UpstreamRequestFailed(403, "A session may only use the kernel this host started for a notebook")

    def _runs_kernel(self, kernel: object) -> bool:
        """Whether a session's `kernel` field names a notebook's kernel by id."""
        if not isinstance(kernel, dict) or not kernel.keys() <= _SESSION_KERNEL_KEYS:
            return False
        kernel_id = kernel.get("id")
        with self._state_lock:
            return isinstance(kernel_id, str) and any(known.kernel_id == kernel_id for known in self._kernels.values())

    async def open_http(
        self,
        method: str,
        path: str,
        query: Iterable[tuple[str, str]],
        headers: Iterable[tuple[str, str]],
        body: AsyncIterator[bytes] | None,
    ) -> httpx.Response:
        """Send the browser's request to upstream *path*; the caller closes the streaming response."""
        server = await asyncio.to_thread(self.ensure_running)
        if self._async_client is None:
            self._async_client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(_REQUEST_SECONDS, read=None))
        request = self._async_client.build_request(
            method,
            f"{server.http_base}{_upstream_target(path, query)}",
            headers=[*browser_request_headers(headers), *server.headers.items()],
            content=body,
        )
        with unreachable("Jupyter server"):
            return await self._async_client.send(request, stream=True)

    async def open_websocket(self, path: str, query: Iterable[tuple[str, str]], subprotocols: Sequence[str]) -> ClientConnection:
        """Connect to the upstream WebSocket *path*, `UpstreamUnavailable` when it refuses or cannot be reached."""
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException

        server = await asyncio.to_thread(self.ensure_running)
        url = f"ws://127.0.0.1:{server.port}{_upstream_target(path, query)}"
        try:
            return await connect(
                url,
                additional_headers=server.headers,
                subprotocols=websocket_subprotocols(subprotocols),
                max_size=None,
                compression=None,
                ping_interval=None,
                proxy=None,
            )
        except (OSError, WebSocketException, TimeoutError) as exc:
            raise UpstreamUnavailable(f"Jupyter server refused the connection: {exc}") from exc


def websocket_subprotocols(names: Sequence[str]) -> list[Subprotocol] | None:
    """*names* as a WebSocket client takes them, None for none."""
    from websockets.typing import Subprotocol

    return [Subprotocol(name) for name in names] or None


_host: JupyterHost | None = None
_host_lock = threading.Lock()


def host() -> JupyterHost:
    """The process-wide `JupyterHost`, stopped at exit."""
    global _host
    with _host_lock:
        if _host is None:
            _host = JupyterHost()
            atexit.register(_host.stop)
        return _host


async def shutdown() -> None:
    """Stop the server with its kernels and close the proxy's client."""
    with _host_lock:
        current = _host
    if current is not None:
        await asyncio.to_thread(current.stop)
        await current.aclose()
