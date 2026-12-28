# Waiting and run time

**Look at**
```python
HOUR = 3_600_000
# Wall time of the waves by part and period, each instant counted once: percent. First how many waves know it
covered = waves.drop_nulls("period").filter("isCovered")
print(covered.group_by("period").len())
parts = covered.select("period", "runtimeParts").explode("runtimeParts").unnest("runtimeParts").group_by("part", "period").agg(pl.col("ms").sum())
print(parts.with_columns(pl.col("ms") / pl.col("ms").sum().over("period") * 100).sort("period", "part").pivot("period", index="part", values="ms"))
# Gate runs, all time: runs, failed, hours queued, hours run. Then the slowest steps: runs, hours
print(gates.group_by("kind").agg(pl.len(), failed=(pl.col("outcome") == "failed").sum(), queued=pl.col("queueMs").sum() / HOUR, run=pl.col("runMs").sum() / HOUR).sort("kind"))
print(gates.select("steps").explode("steps").drop_nulls().unnest("steps").group_by("name").agg(pl.len(), hours=pl.col("durationMs").sum() / HOUR).sort("hours", descending=True).head(5))
# Where task time went, all time: tasks measured, hours
time_parts = pl.col("queuedMs", "modelMs", "toolsMs", "testsMs", "reviewMs")
print(tasks.select(time_parts.count()), tasks.select(time_parts.sum() / HOUR))
# Median minutes from start to merge per period
print(waves.drop_nulls(["period", "startToMergeMs"]).group_by("period").agg(pl.len(), minutes=pl.col("startToMergeMs").median() / 60_000).sort("period"))
```
```bash
# The same and the waits for earlier waves, before and after a time or release
factory insights '{"split":"2026-12-24T00:00:00Z"}' | sed -n '/^Merged waves/,/^Coder models/p'
```

A single wave's lanes, its core waits and its slowest commands: `factory insights '{"wave":"<tag>"}'`.

**Read it**
- `gateRun` high: which step, and does it run more often than needed? `gateQueue` or `slotWait` high: the machine is full, not the factory slow
- `unaccounted` high: nothing recorded ran. Look at that wave's timeline before you explain it
- Two suites side by side on the same cores both take twice as long: more parallel runs are no gain when cores are the limit

**Misleads**
- `orchestrating` is only agent time before the wave's first coder or documenter starts, not the orchestrators' share: their later turns, reviews and scouts count as `agents`. Where parts overlap, one takes the instant by precedence
- A coder's waiting share can read above 1,000 %: an answer it waited for is not part of its wall time. Read the minutes, not the share
- Parts of a task's time overlap, and older waves lack model, tool and review time. Never compare their sums without the counts beside them
- Start to merge grows with the tasks in a wave. Compare waves of similar size, or time per task
- The machine is shared with the user's sessions and other plans: a slow hour is no regression. `from` and `to` narrow the `machine` section alone
- Benchmarks and suites that ran beside many agents measure the load too

**Baselines**
- Median start to merge: 12 min before, 38 min recent, with 4.1 and 7.4 tasks a wave.
- Recent wall time: agents 57 %, gates 22 %, orchestrating 8 %, unaccounted 7 %, each queue 2 %
- All time: landing gates ran 30 h in 404 runs, 41 failed
- A core-wait outage on 2026-12-25 is fixed and still in the averages

**Code** (`packages/agent-factory/src/`): `stats/insights-runtime.ts` (parts and their precedence), `stats/insights-task-times.ts`, `stats/insights-machine.ts`, `pool/core-budget.ts` (cores), `wave/wave-queue.ts` (waits between waves), `task/gates.ts`; the gates themselves: `factory.yaml` and `factory/gates.sh`
