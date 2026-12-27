# Backend, engine and blocked event loops

A request passes the backend (Python), genai-host and the Pi service (both Bun). Areas nest, so follow one slow request down with `--trace`:

| Area | Time in |
|---|---|
| `http.request` | the whole request, without awaited model time |
| `engine.call` | genai-host's engine method, e.g. `transcript` |
| `pi.call` | the Pi service's method, e.g. `sessions.transcript` |
| `child.git`, `child.factory` | commands the backend started |
| `loop.stall` | a process that answered nobody for 200 ms or more |

- `http.request` high, all below it low: the backend's own work, or waiting for a core
- `engine.call` high, `pi.call` low: genai-host, or the way there
- `loop.stall`: everything in that process waited. Find what ran at the same time:

```python
from datetime import date, timedelta
import polars as pl
from perf.store import scan_records

records = scan_records(date.today() - timedelta(days=1), date.today()).filter(instance="production").collect()
started = pl.col("at") - pl.duration(milliseconds=pl.col("ms"))
# The longest stall; prints nothing when there was none
for stall in records.filter(area="loop.stall").sort("ms", descending=True).head(1).iter_rows(named=True):
    begin = stall["at"] - timedelta(milliseconds=stall["ms"])
    print(stall["name"], stall["ms"], records.filter(pl.col("ms").is_not_null(), pl.col("at") >= begin, started <= stall["at"])
          .sort("ms", descending=True).select("area", "name", "ms").head(10))
```

**Code**

| Part | File |
|---|---|
| Request records, stalls | `src/backend/request_records.py` |
| Engine client | `src/lib/threads/engine.py` |
| genai-host | `genai-host/src/engine/index.ts`, `genai-host/src/server.ts` |
| Pi service | `packages/harness-bridge/src/pi/service/server.ts`, `sessions.ts`, `eventLog.ts` |
| git commands | `src/lib/foundation/git.py` |

**Benchmark**: none for routes in general. Time a read-only route against dev, and keep its first answer apart

**Pitfalls**
- What overlaps a stall is a suspect, not the cause: requests that only waited overlap it too
- Work of agents outside the app, such as test runs, is in no record but slows all of them: see the `load` column
