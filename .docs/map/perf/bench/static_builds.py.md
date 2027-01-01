# `perf/bench/static_builds.py`

What benchmarks of static frontend exports share: serving and naming the builds, and a browser's input and traces.

## Directory

- [`perf/bench/`](../bench.md)

## Imports

- [`perf/bench/common.py`](common.py.md)
- [`perf/recorder.py`](../recorder.py.md)
- [`src/backend/reverse_proxy.py`](../../src/backend/reverse_proxy.py.md)
- [`src/backend/ui.py`](../../src/backend/ui.py.md)
- [`src/lib/foundation/upstream.py`](../../src/lib/foundation/upstream.py.md)

## Imported by

- [`perf/bench/canvas.py`](canvas.py.md)
- [`perf/bench/page.py`](page.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Build`](#interface-Build) | class | ×2 | ×5 |  | `perf/bench/static_builds.py:88-91` |
| [`DevTools`](#interface-DevTools) | class | ×2 | ×3 | A second line to the tab of a `Page`: input, scripts and traces. | `perf/bench/static_builds.py:218-299` |
| [`EFFECT_TIMEOUT_SECONDS`](#interface-EFFECT_TIMEOUT_SECONDS) | constant | ×2 | ×3 |  | `perf/bench/static_builds.py:60` |
| [`MEASURED_CATEGORIES`](#interface-MEASURED_CATEGORIES) | constant | ×2 | ×3 |  | `perf/bench/static_builds.py:64` |
| [`MeasurementError`](#interface-MeasurementError) | class | ×2 | ×8 | An action did not have its effect, or the trace does not show it. | `perf/bench/static_builds.py:67-68` |
| [`REST_SECONDS`](#interface-REST_SECONDS) | constant | ×2 | ×8 |  | `perf/bench/static_builds.py:59` |
| [`ServedBuild`](#interface-ServedBuild) | class | ×2 | ×4 |  | `perf/bench/static_builds.py:95-128` |
| [`Trace`](#interface-Trace) | class | ×2 | ×15 | What the browser recorded of one action, in the page that got its input. | `perf/bench/static_builds.py:142-215` |
| [`add_build_argument`](#interface-add_build_argument) | function | ×2 | ×2 | Add the repeatable `--build`; `chosen_builds` reads it. | `perf/bench/static_builds.py:310-315` |
| [`at_pace`](#interface-at_pace) | function | ×2 | ×2 | Each thing when it is due after the one before. | `perf/bench/static_builds.py:302-307` |
| [`chosen_builds`](#interface-chosen_builds) | function | ×2 | ×2 |  | `perf/bench/static_builds.py:318-322` |
| [`recording_under`](#interface-recording_under) | function | ×2 | ×2 | Record the block's results under the commit of *build*; where that is not certain they are dropped with a note. | `perf/bench/static_builds.py:379-390` |
| [`served`](#interface-served) | function | ×2 | ×2 | Serve a build and the backend as one origin, as production does. | `perf/bench/static_builds.py:401-412` |
| [`taking_turns`](#interface-taking_turns) | function | ×2 | ×2 | Each build once per run, so that machine load hits all alike. | `perf/bench/static_builds.py:370-375` |
| [`BLOCKING_FRAME_MS`](#interface-BLOCKING_FRAME_MS) | constant | ×1 | ×1 |  | `perf/bench/static_builds.py:61` |
| [`TraceEvent`](#interface-TraceEvent) | class | ×1 | ×1 |  | `perf/bench/static_builds.py:71-76` |
| [`BUILD_COMMAND`](#interface-BUILD_COMMAND) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:45` |
| [`BUILD_FOLDER`](#interface-BUILD_FOLDER) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:44` |
| [`BUILD_SOURCES`](#interface-BUILD_SOURCES) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:47` |
| [`BUILD_SUBMODULE`](#interface-BUILD_SUBMODULE) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:48` |
| [`BuildFiles`](#interface-BuildFiles) | class | ×0 | ×0 | One static export, with the headers production sends. | `perf/bench/static_builds.py:393-397` |
| [`BuildOrigin`](#interface-BuildOrigin) | class | ×0 | ×0 | The commit a build holds for certain, and when it was built. | `perf/bench/static_builds.py:79-84` |
| [`IGNORED_BUILD_SETTINGS`](#interface-IGNORED_BUILD_SETTINGS) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:50` |
| [`INPUT_EVENT_TYPES`](#interface-INPUT_EVENT_TYPES) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:63` |
| [`PAGE_HOST`](#interface-PAGE_HOST) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:52` |
| [`REPLACED_HEADERS`](#interface-REPLACED_HEADERS) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:53` |
| [`Shown`](#interface-Shown) | class | ×0 | ×0 | An input or a frame and when its picture was on screen, in ms of the trace's clock. | `perf/bench/static_builds.py:131-139` |
| [`WEBSOCKET_HANDSHAKE_HEADERS`](#interface-WEBSOCKET_HANDSHAKE_HEADERS) | constant | ×0 | ×0 |  | `perf/bench/static_builds.py:55-57` |
| [`api_headers`](#interface-api_headers) | function | ×0 | ×0 | The browser's headers, as if the page had the backend's own origin: it refuses others. | `perf/bench/static_builds.py:466-470` |
| [`api_target`](#interface-api_target) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:461-463` |
| [`build_app`](#interface-build_app) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:415-431` |
| [`build_argument`](#interface-build_argument) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:332-339` |
| [`default_build`](#interface-default_build) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:325-329` |
| [`forward_request`](#interface-forward_request) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:434-443` |
| [`forward_websocket`](#interface-forward_websocket) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:446-458` |
| [`git`](#interface-git) | function | ×0 | ×0 |  | `perf/bench/static_builds.py:366-367` |
| [`origin_of`](#interface-origin_of) | function | ×0 | ×0 | What *build_folder* was built from, None unless that is its checkout's present commit for certain. | `perf/bench/static_builds.py:342-363` |

<a id="interface-Build"></a>

**`Build`** · `perf/bench/static_builds.py:88-91` · class · ×2 files · ×5 uses

```python
class Build
```

<a id="interface-DevTools"></a>

**`DevTools`** · `perf/bench/static_builds.py:218-299` · class · ×2 files · ×3 uses

```python
class DevTools
```

A second line to the tab of a `Page`: input, scripts and traces.

<a id="interface-EFFECT_TIMEOUT_SECONDS"></a>

**`EFFECT_TIMEOUT_SECONDS`** · `perf/bench/static_builds.py:60` · constant · ×2 files · ×3 uses

```python
EFFECT_TIMEOUT_SECONDS
```

<a id="interface-MEASURED_CATEGORIES"></a>

**`MEASURED_CATEGORIES`** · `perf/bench/static_builds.py:64` · constant · ×2 files · ×3 uses

```python
MEASURED_CATEGORIES
```

<a id="interface-MeasurementError"></a>

**`MeasurementError`** · `perf/bench/static_builds.py:67-68` · class · ×2 files · ×8 uses

```python
class MeasurementError(RuntimeError)
```

An action did not have its effect, or the trace does not show it.

<a id="interface-REST_SECONDS"></a>

**`REST_SECONDS`** · `perf/bench/static_builds.py:59` · constant · ×2 files · ×8 uses

```python
REST_SECONDS
```

<a id="interface-ServedBuild"></a>

**`ServedBuild`** · `perf/bench/static_builds.py:95-128` · class · ×2 files · ×4 uses

```python
class ServedBuild
```

<a id="interface-Trace"></a>

**`Trace`** · `perf/bench/static_builds.py:142-215` · class · ×2 files · ×15 uses

```python
class Trace
```

What the browser recorded of one action, in the page that got its input.

<a id="interface-add_build_argument"></a>

**`add_build_argument`** · `perf/bench/static_builds.py:310-315` · function · ×2 files · ×2 uses

```python
def add_build_argument(parser: argparse.ArgumentParser) -> None
```

Add the repeatable `--build`; `chosen_builds` reads it.

<a id="interface-at_pace"></a>

**`at_pace`** · `perf/bench/static_builds.py:302-307` · function · ×2 files · ×2 uses

```python
def at_pace[T](things: Sequence[T], interval_seconds: float) -> Iterator[T]
```

Each thing when it is due after the one before.

<a id="interface-chosen_builds"></a>

**`chosen_builds`** · `perf/bench/static_builds.py:318-322` · function · ×2 files · ×2 uses

```python
def chosen_builds(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> list[Build]
```

<a id="interface-recording_under"></a>

**`recording_under`** · `perf/bench/static_builds.py:379-390` · function · ×2 files · ×2 uses

```python
def recording_under(build: Build, instance: Instance) -> Iterator[None]
```

Record the block's results under the commit of *build*; where that is not certain they are dropped with a note.

<a id="interface-served"></a>

**`served`** · `perf/bench/static_builds.py:401-412` · function · ×2 files · ×2 uses

```python
def served(folder: Path, backend_url: str) -> Iterator[ServedBuild]
```

Serve a build and the backend as one origin, as production does.

<a id="interface-taking_turns"></a>

**`taking_turns`** · `perf/bench/static_builds.py:370-375` · function · ×2 files · ×2 uses

```python
def taking_turns(builds: Sequence[Build], run_count: int) -> Iterator[Build]
```

Each build once per run, so that machine load hits all alike.

<a id="interface-BLOCKING_FRAME_MS"></a>

**`BLOCKING_FRAME_MS`** · `perf/bench/static_builds.py:61` · constant · ×1 files · ×1 uses

```python
BLOCKING_FRAME_MS
```

<a id="interface-TraceEvent"></a>

**`TraceEvent`** · `perf/bench/static_builds.py:71-76` · class · ×1 files · ×1 uses

```python
class TraceEvent(TypedDict)
```

<a id="interface-BUILD_COMMAND"></a>

**`BUILD_COMMAND`** · `perf/bench/static_builds.py:45` · constant · ×0 files · ×0 uses

```python
BUILD_COMMAND
```

<a id="interface-BUILD_FOLDER"></a>

**`BUILD_FOLDER`** · `perf/bench/static_builds.py:44` · constant · ×0 files · ×0 uses

```python
BUILD_FOLDER
```

<a id="interface-BUILD_SOURCES"></a>

**`BUILD_SOURCES`** · `perf/bench/static_builds.py:47` · constant · ×0 files · ×0 uses

```python
BUILD_SOURCES
```

<a id="interface-BUILD_SUBMODULE"></a>

**`BUILD_SUBMODULE`** · `perf/bench/static_builds.py:48` · constant · ×0 files · ×0 uses

```python
BUILD_SUBMODULE
```

<a id="interface-BuildFiles"></a>

**`BuildFiles`** · `perf/bench/static_builds.py:393-397` · class · ×0 files · ×0 uses

```python
class BuildFiles(UiFiles)
```

One static export, with the headers production sends.

<a id="interface-BuildOrigin"></a>

**`BuildOrigin`** · `perf/bench/static_builds.py:79-84` · class · ×0 files · ×0 uses

```python
class BuildOrigin(NamedTuple)
```

The commit a build holds for certain, and when it was built.

<a id="interface-IGNORED_BUILD_SETTINGS"></a>

**`IGNORED_BUILD_SETTINGS`** · `perf/bench/static_builds.py:50` · constant · ×0 files · ×0 uses

```python
IGNORED_BUILD_SETTINGS
```

<a id="interface-INPUT_EVENT_TYPES"></a>

**`INPUT_EVENT_TYPES`** · `perf/bench/static_builds.py:63` · constant · ×0 files · ×0 uses

```python
INPUT_EVENT_TYPES
```

<a id="interface-PAGE_HOST"></a>

**`PAGE_HOST`** · `perf/bench/static_builds.py:52` · constant · ×0 files · ×0 uses

```python
PAGE_HOST
```

<a id="interface-REPLACED_HEADERS"></a>

**`REPLACED_HEADERS`** · `perf/bench/static_builds.py:53` · constant · ×0 files · ×0 uses

```python
REPLACED_HEADERS
```

<a id="interface-Shown"></a>

**`Shown`** · `perf/bench/static_builds.py:131-139` · class · ×0 files · ×0 uses

```python
class Shown(NamedTuple)
```

An input or a frame and when its picture was on screen, in ms of the trace's clock.

<a id="interface-WEBSOCKET_HANDSHAKE_HEADERS"></a>

**`WEBSOCKET_HANDSHAKE_HEADERS`** · `perf/bench/static_builds.py:55-57` · constant · ×0 files · ×0 uses

```python
WEBSOCKET_HANDSHAKE_HEADERS
```

<a id="interface-api_headers"></a>

**`api_headers`** · `perf/bench/static_builds.py:466-470` · function · ×0 files · ×0 uses

```python
def api_headers(connection: Request | WebSocket, backend: httpx.AsyncClient) -> list[tuple[str, str]]
```

The browser's headers, as if the page had the backend's own origin: it refuses others.

<a id="interface-api_target"></a>

**`api_target`** · `perf/bench/static_builds.py:461-463` · function · ×0 files · ×0 uses

```python
def api_target(connection: Request | WebSocket) -> str
```

<a id="interface-build_app"></a>

**`build_app`** · `perf/bench/static_builds.py:415-431` · function · ×0 files · ×0 uses

```python
def build_app(folder: Path, backend_url: str) -> Starlette
```

<a id="interface-build_argument"></a>

**`build_argument`** · `perf/bench/static_builds.py:332-339` · function · ×0 files · ×0 uses

```python
def build_argument(text: str) -> Build
```

<a id="interface-default_build"></a>

**`default_build`** · `perf/bench/static_builds.py:325-329` · function · ×0 files · ×0 uses

```python
def default_build(parser: argparse.ArgumentParser) -> Build
```

<a id="interface-forward_request"></a>

**`forward_request`** · `perf/bench/static_builds.py:434-443` · function · ×0 files · ×0 uses

```python
async def forward_request(request: Request) -> Response
```

<a id="interface-forward_websocket"></a>

**`forward_websocket`** · `perf/bench/static_builds.py:446-458` · function · ×0 files · ×0 uses

```python
async def forward_websocket(websocket: WebSocket) -> None
```

<a id="interface-git"></a>

**`git`** · `perf/bench/static_builds.py:366-367` · function · ×0 files · ×0 uses

```python
def git(checkout: Path, *arguments: str) -> str
```

<a id="interface-origin_of"></a>

**`origin_of`** · `perf/bench/static_builds.py:342-363` · function · ×0 files · ×0 uses

```python
def origin_of(build_folder: Path) -> BuildOrigin | None
```

What *build_folder* was built from, None unless that is its checkout's present commit for certain.
