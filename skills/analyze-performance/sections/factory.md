# Factory: views, commands and waits

**Look at**
- `child.factory`, per action: each call starts a process
- `http.request` `GET /api/factory/read` and `POST /api/factory/call`: the views' reads
- `browser.interaction`: `open_plans.shown`, `open_board.shown`
- `ws.sent` `/api/factory/changes factory_changed`: how often the views are told to read again

**Benchmarks**
- `perf.bench.factory_views`: the first read of the Plans view and the task board, each read also alone
- `factory slot --use measurement -- bun scripts/measure-looks.ts "$PWD" 60 idle` in `packages/agent-factory`: what one running task costs a minute in waits, notices and board, on a synthetic store. About 100 s. Give another checkout's `packages/agent-factory` as the root to compare two versions

**Code**

| Part | File |
|---|---|
| Command per call | `src/lib/factory_client/factory_cli.py` |
| What each view reads | `src/frontend/lib/client/state/factoryViews.ts` (the benchmark repeats it: change both) |
| Answers | `packages/agent-factory/src/actions/`, `src/task/task-views.ts` |
| Waits | `packages/agent-factory/src/wave/wave-wait.ts` |

**Baselines** (dev, first reads, compressed, p50 of 5 runs; 2026-12-27, load about 3)

| View | As the page asks | Whole answers, as before |
|---|---|---|
| Plans view | 0.67 s, 123 KB | 0.86 s, 1,273 KB |
| Task board | 0.94 s, 61 KB | 0.94 s, 264 KB |

- The board's time is `waves.list` (0.9 s), which smaller rows do not shorten: the server's work decides it, not the bytes

**Decided by the user**
- No long-running factory process in place of one process per call: rejected as too complex

**Pitfalls**
- The store grows with every plan. Compare two versions on the same store and day
- The factory measured is the installed release, not your worktree's code, unless the preview or script runs yours
- When it is slow, agents usually run too: the `load` column matters most here
