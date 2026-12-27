# Orchestration overhead

What a wave costs beside writing and reviewing code. An orchestrator is resumed for every event with its whole context, so it pays for each wake-up with its context, and for everything new it is told or reads with cache writes.

**Look at**
```bash
# Per period: orchestrators, dollars, turns, cache writes per turn, relay turns that changed something and that did not
jq -c 'map(select(.orchestrator)) | group_by(.period)[] | {period: .[0].period, orchestrators: length, cost: map(.cost // 0) | add | round, turns: map(.figures.turns // 0) | add,
  writesPerTurn: ((map(.figures.input.cacheWrite // 0) | add) / (map(.figures.turns // 0) | add) | round),
  changed: map(.orchestrator.relays.changed) | add, acknowledged: map(.orchestrator.relays.acknowledged) | add}' agents.json
# Share of all cost per period, orchestrators alone
jq -c 'group_by(.period)[] | {period: .[0].period, share: ((map(select(.role == "orchestrator") | .cost // 0) | add) / (map(.cost // 0) | add) * 100 | round)}' agents.json
# Wake-ups by reason with their cost, and how many waves recorded them
jq -c '[.measures[] | select(.wakeUps)] | {waves: length, byReason: ([.[].wakeUps[]] | group_by(.reason)
  | map({reason: .[0].reason, count: map(.count) | add, acted: map(.acted) | add, cost: map(.cost // 0) | add}))}' insights.json
# Orchestrator and whole cost per started task by wave size, recent waves
jq -r '(.tasks | group_by(.wave) | map({key: .[0].wave, value: length}) | from_entries) as $n | .summary.from as $f
  | [.measures[] | select(.startedAt != null and .startedAt >= $f and $n[.wave]) | . + {n: $n[.wave]}]
  | group_by(if .n == 1 then 1 elif .n < 6 then 2 elif .n < 13 then 3 else 4 end)[]
  | (map(.n) | add) as $t | [(map(.n) | "\(min)-\(max) tasks"), "\(length) waves"] + ([(map(.orchestratorCost // 0) | add) / $t, (map(.cost // 0) | add) / $t] | map(. * 100 | round / 100)) | @tsv' insights.json
```

**Read it**
- Wake-ups with `acted` far below `count`: the reason is a candidate for not waking at all
- Before and after a release, by coder model: `factory insights '{"split":"<commit or ISO time>"}' | sed '/^Stands out/,$d'`

**Misleads**
- `acted` and `changed` count recorded actions. A turn without one may have made a decision or answered a coder: read a few before you call it waste
- A high share is not waste by itself: a well-cut wave saves coder rounds. Judge the whole cost per merged task
- `overhead` of the insights covers all time and adds scouts, which are undercounted. It holds no supervisor
- The split prints medians per wave, nothing per merged task: check that both sides have waves of similar size
- One-task waves often run without an orchestrator, so they look cheap
- Wake-ups are recorded only since `factory-lean`. Zero waves means none ended yet, not none woken

**Baselines**
- 30 % of cost in recent waves, 35 % before. $9.41 per orchestrator, $3.85 before
- Recent relay turns: 570 changed something, 779 did not
- Over 72 h from 2026-12-23T23:20Z: 365 of 878 wake-ups without a detectable action, $202. 68 % of what orchestrators were told was sync diffs, removed since (*one-off*)
- Orchestrator cost per task: $1.08 in waves of 2 to 5 tasks, $0.87 in those of 13 and more

**Ruled out**
- One orchestrator for several waves: simulated, $473 against $434 separately (*one-off*)
- Small waves merged for the sake of overhead: a wave stays one specification, cut into commitable milestones

**Code** (`packages/agent-factory/src/`): `wave/orchestrator.ts` (turns), `wave/wave-build.ts` (what wakes it), `central-worktree/sync.ts` (sync notices), `wave/orchestration-closing.ts`, `stats/insights-comparison.ts` (wake-ups, split)
