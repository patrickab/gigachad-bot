# Waiting and run time

**Look at**
```bash
# Wall time of the waves by part and period, each instant counted once: percent
jq -c '.summary as $s | (.measures | map({key: .wave, value: .startedAt}) | from_entries) as $began
  | [.runtime.waves[] | $began[.wave] as $b | select($b != null and $b >= $s.baselineFrom and .breakdown) | {p: (if $b >= $s.from then "recent" else "before" end), parts: .breakdown.parts}]
  | group_by(.p)[] | (map(.parts[].ms // 0) | add) as $all
  | {period: .[0].p, waves: length} + (map(.parts | to_entries[]) | group_by(.key) | map({key: .[0].key, value: ((map(.value.ms // 0) | add) / $all * 100 | round)}) | from_entries)' insights.json
# Gate runs, all time: runs, failed, hours queued, hours run. Then the slowest steps: runs, hours
jq -r 'def hours: . / 360000 | round / 10; .runtime.total | (.gates | to_entries[] | [.key, .value.runs, .value.failed, (.value.queueMs | hours), (.value.runMs | hours)]),
  (.steps[:5][] | [.name, .runs, (.ms | hours)]) | @tsv' insights.json
# Where task time went, all time: tasks measured, hours
jq -c '. as $d | [("queuedMs", "modelMs", "toolsMs", "testsMs", "reviewMs") as $k
  | {($k): [($d.taskTimes | map(select(.[$k] != null)) | length), (($d.taskTimes | map(.[$k] // 0) | add) / 3600000 | round)]}] | add' insights.json
# Median minutes from start to merge per period
jq -c '.summary as $s | [.measures[] | select(.startToMergeMs and .startedAt >= $s.baselineFrom)] | group_by(.startedAt >= $s.from)[]
  | {recent: (.[0].startedAt >= $s.from), waves: length, minutes: (map(.startToMergeMs) | sort | .[length / 2 | floor] / 60000 | round)}' insights.json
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
- Parts of `taskTimes` overlap, and older waves lack model, tool and review time. Never compare their sums without the counts beside them
- Start to merge grows with the tasks in a wave. Compare waves of similar size, or time per task
- The machine is shared with the user's sessions and other plans: a slow hour is no regression. `from` and `to` narrow the `machine` section alone
- Benchmarks and suites that ran beside many agents measure the load too

**Baselines**
- Median start to merge: 12 min before, 38 min recent, with 4.1 and 7.4 tasks a wave.
- Recent wall time: agents 57 %, gates 22 %, orchestrating 8 %, unaccounted 7 %, each queue 2 %
- All time: landing gates ran 30 h in 404 runs, 41 failed
- A core-wait outage on 2026-12-25 is fixed and still in the averages

**Code** (`packages/agent-factory/src/`): `stats/insights-runtime.ts` (parts and their precedence), `stats/insights-task-times.ts`, `stats/insights-machine.ts`, `pool/core-budget.ts` (cores), `wave/wave-queue.ts` (waits between waves), `task/gates.ts`; the gates themselves: `factory.yaml` and `factory/gates.sh`
