# Session start

**Look at**
- `session`: `start` is the user's wait. Its parts are `worktree_open` and `session_create`; `process_spawn`, `agent_ready` and `prompt_sent` follow behind it
- `detail.spare` of `start`: whether a prepared session was used, else why not. A slow average often only means fewer spares
- `browser.interaction`: `new_session.*`, `send.own_message`, `send.first_output`
- `child.factory` `workspaces.open`: the worktree. `model.session` `first_output`: the model, not the app

```python
from datetime import date, timedelta
import polars as pl
from perf.store import scan_records

starts = scan_records(date.today() - timedelta(days=7), date.today()).filter(area="session", name="start", instance="production")
print(starts.with_columns(spare=pl.col("detail").str.json_path_match("$.spare"))
      .group_by("spare", "outcome").agg(pl.len(), p50=pl.col("ms").median(), p95=pl.col("ms").quantile(0.95)).collect())
```

**Benchmark**: `perf.bench.session_start`. It creates and deletes real sessions and takes a real worktree in a repository the factory knows. Give `--folder` a throwaway git repository to leave the worktree out

**Code**

| Part | File |
|---|---|
| Start, spares | `src/lib/threads/user_threads.py`, `src/lib/threads/spare_threads.py` |
| Worktree | `src/lib/threads/thread_workspaces.py`, `packages/agent-factory/src/pool/pi-slots.ts`, `pi-slots-folder.ts` |
| Agent process | `launch.ts`, `piProcess.ts` and `service/sessions.ts` in `packages/harness-bridge/src/pi/` |
| Setup before a process starts | `genai-host/src/engine/threadSetup.ts` |
| Page, announced start | `PiTab.tsx` in `src/frontend/features/pi/`, `features/mobile/new/NewSession.tsx`, `features/threads/threadStart.tsx` |

**Baselines**, before the announced start and the faster workspace opening and Pi start ([report](../../../perf/reports/2027-01-01-1135-optimization.md))
- Benchmark on dev, gigachad-bot repository (`175f9165e6`, `013854fe`): p50 930-943 ms without a spare, 55-58 ms with one
- Production, user starts (29 Dec to 1 Jan): with a spare p50 194 ms; 4 of 16 without one, 0.2-9 s, each the first in its folder for 24 h
- Without a worktree (2026-12-27, dev, throwaway folder): 0.06 s with a spare, 0.7 s without
- Pi process in a linked worktree, spawn to first answer, after the faster start: p50 689 ms, of it bare Pi 318 ms and the factory extension about 96 ms

**Pitfalls**
- A spare exists only where a session was started in the last 24 h or announced while its message was typed, for a tenth of the pi-slots at most, and is made again within about a minute. Several starts in a row therefore include cold ones
- A preview prepares no spares and runs the installed factory release: it shows neither an announced start nor a factory change. Do not compare its figures with dev's
- The benchmark's `without_spare` also holds its titled starts; in a preview that is every start
- The first start after a deploy is cold
- Measure a Pi process start in a linked worktree: a plain folder does not load the factory's workspace code
- Pi compiles each extension once per path, so the first start from a new path is much slower (factory extension once 1555 ms, then 80-90 ms). Every factory promotion is a new path
