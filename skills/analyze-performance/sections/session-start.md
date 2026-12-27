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
| Page | `src/frontend/features/pi/PiTab.tsx` |

**Baselines** (2026-12-26, gigachad-bot repository, create plus agent ready)
- With a spare 0.2-0.7 s. Without one 5.2 s, measured before the process started in parallel with the session: measure again
- In a throwaway folder without a worktree (2026-12-27, dev, 4 and 6 runs): 0.06 s with a spare, 0.7 s without
- Bare Pi answers after 0.27 s, with all extensions of a user session after 0.73 s

**Pitfalls**
- A spare exists only where a session was started in the last 24 h, for a tenth of the pi-slots at most, and is made again within about a minute. Several starts in a row therefore include cold ones
- A preview prepares no spares
- The first start after a deploy is cold
