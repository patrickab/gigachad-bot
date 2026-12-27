# Data transfer and polling

**Look at**
- `perf.report --browser`, table of requests and socket messages a minute: `background` ones cost data while the user does nothing
- `http.request` by bytes, per route. `ws.sent` by bytes, per socket and message type: summed per minute, so read its totals, never its percentiles

```python
from datetime import date, timedelta
import polars as pl
from perf.store import scan_records

pl.Config(tbl_rows=15, fmt_str_lengths=60)
records = scan_records(date.today() - timedelta(days=7), date.today()).filter(instance="production")
print(records.filter(pl.col("area").is_in(["http.request", "ws.sent"])).group_by("area", "name")
      .agg(events=pl.col("count").sum(), mb=pl.col("bytes").sum() / 1e6).sort("mb", descending=True).head(15).collect())
```

**Code**

| Part | File |
|---|---|
| Polls | `src/frontend/hooks/usePolling.ts` and what imports it |
| Factory reads, one declaration per view | `src/frontend/lib/client/state/factoryViews.ts`, `factoryReads.ts` |
| Notices of changes | `src/lib/factory_client/factory_changes.py`, `src/lib/host_files/checkout_watch.py` |
| Thread events | `src/backend/thread_feed.py`, `src/frontend/lib/client/streams/threadSocket.ts` |

**Decide in this order**
1. Does anyone look at it? A hidden view reads nothing
2. Can a change announce itself? Then read on the notice, with a slow poll (30-60 s) for what cannot announce itself, such as a killed agent
3. Is the answer often the same? Then a 304 (`GET /api/factory/read` does this)
4. Only then make the answer smaller

**Ruled out by measurement**
- The poll of a session's workspace: 2.4 ms per read

**Pitfalls**
- HTTP bytes are counted compressed, socket bytes uncompressed: never rank them against each other
- A 304 still costs the server's whole work. Look at `ms` too, not only at bytes
