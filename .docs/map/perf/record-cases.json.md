# `perf/record-cases.json`

Shared test cases that hold the Python and TypeScript performance recorders to the same record line format.

Each case pairs an event given to a recorder with the line it must write. Without them the two writers could drift apart and the reports would read mixed formats.

Provides:
- The expected line per event, read by `tests/test_perf_recorder.py` and `genai-host/test/perfRecorder.test.ts`

Invariants:
- A change of the line format changes these cases, both recorders and the line columns in `perf/store.py` together

Facts:
- The cases fix: times in UTC with milliseconds, and a count of 1, an invalid trace and an empty detail left out
- The expected lines name no commit

## Directory

- [`perf/`](../perf.md)
