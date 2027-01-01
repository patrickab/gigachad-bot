# `perf/bench`

Commands that measure user-visible waits and sizes on demand, to compare commits and instances.

Each benchmark is a command of its own (`python -m perf.bench.<name>`): starting a session, searching all sessions, opening a long session, the first load of the factory's views, the drawing canvas, the script size per page of a frontend build, and a run through the web page, which can also measure typing. All but the one for the script size need a running backend, by default the development one.

Most time their own requests: such a command finds the backend's address and the checkout it runs from, repeats its measurement for each variant, stores every single result as a performance record under the measured checkout's commit, and ends with a small table. A failed request ends the command, so failures never mix into the times. They send no prompt, and the one that starts sessions deletes each right after its measurement.

Two drive a headless browser instead. The run through the page goes through the app on desktop and phone size and measures nothing of it itself: the page records its waits, the backend stores them, and the command reads them back, prints a browser report per device and fails when an expected record is missing; it creates its own content, sends short prompts to a model and removes the content afterwards. The canvas benchmark times drawing, editing and moving on the canvas from the browser's traces, until the picture is on screen. The page command's typing measurement, run with named builds or alone, uses traces the same way for the wait per key press in a long session, idle and while a scripted answer streams in, with no model asked. Both trace measurements serve static builds of the frontend themselves (`static_builds.py`), so that several versions can be compared in turn under the same load, and record each result under its build's commit, or only print it when that commit is not certain.

## Where to change

- Cover a new interaction of the web page in the scripted run, or adapt it to a changed label: `perf/bench/page.py`
- Change how typing is measured: how keys are typed or how the scripted answer streams: `perf/bench/page.py`
- Measure another canvas action, or on a canvas with other content: `perf/bench/canvas.py`

## Parent

- [`perf/`](../perf.md)

## Contents

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`bundle_size.py`](bench/bundle_size.py.md)     | Benchmark of how many script bytes each page of the built web frontend loads at first. |
| [`canvas.py`](bench/canvas.py.md)               | Measures how long the drawing canvas keeps a user waiting: opening, drawing, editing and moving it, on desktop and… |
| [`common.py`](bench/common.py.md)               | Shared base of the benchmarks: finds the backend to measure, times requests and records and prints results. |
| [`factory_views.py`](bench/factory_views.py.md) | Measures the first read of what the factory's Plans view and its task board load for a repository. |
| [`open_session.py`](bench/open_session.py.md)   | Benchmarks how long opening a long agent session takes and how many bytes it moves. |
| [`page.py`](bench/page.py.md)                   | Benchmark that drives the web app in a headless browser and measures what users wait for, typing included. |
| [`search.py`](bench/search.py.md)               | Benchmark of the search over all sessions, for words that many, few and no sessions hold. |
| [`session_start.py`](bench/session_start.py.md) | Benchmarks how long a new agent session takes until it is ready, with and without a spare thread to take over. |
| [`static_builds.py`](bench/static_builds.py.md) | What benchmarks of static frontend exports share: serving and naming the builds, and a browser's input and traces. |

## Entry points

- [`perf/bench/bundle_size.py`](bench/bundle_size.py.md) — `python -m perf.bench.bundle_size`
- [`perf/bench/search.py`](bench/search.py.md) — `python -m perf.bench.search`

## Imports from

- [`perf/`](../perf.md)
- [`src/backend/`](../src/backend.md)
- [`src/lib/foundation/`](../src/lib/foundation.md)
