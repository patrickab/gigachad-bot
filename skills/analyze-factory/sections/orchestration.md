# Orchestration overhead

What a wave costs beside writing and reviewing code. An orchestrator is resumed for every event with its whole context, so it pays for each wake-up with its context, and for everything new it is told or reads with cache writes.

**Look at**
```python
# Per period: orchestrators, dollars, turns, cache writes per turn, relay turns that changed something and that did not
print(agents.drop_nulls(["period", "orchestrator"]).group_by("period").agg(
    pl.len(), pl.col("cost").sum(), turns=field("figures.turns").sum(),
    writes_per_turn=field("figures.input.cacheWrite").sum() / field("figures.turns").sum(),
    changed=field("orchestrator.relays.changed").sum(), acknowledged=field("orchestrator.relays.acknowledged").sum(),
).sort("period"))
# Share of all cost per period in percent, orchestrators alone
share = pl.col("cost").filter(pl.col("role") == "orchestrator").sum() / pl.col("cost").sum() * 100
print(agents.drop_nulls("period").group_by("period").agg(orchestrator_share=share).sort("period"))
# Wake-ups by reason with their cost, all time, and how many waves recorded them
print(waves["wakeUps"].count(), "waves recorded wake-ups")
print(waves.select("wakeUps").explode("wakeUps").drop_nulls().unnest("wakeUps").group_by("reason").agg(pl.col("count", "acted", "cost").sum()).sort("reason"))
# Orchestrator and whole cost per started task by wave size, recent waves
started = pl.col("startedTasks")
size = pl.when(started < 2).then(1).when(started < 6).then(2).when(started < 13).then(6).otherwise(13)
print(waves.filter(pl.col("period") == "recent", started > 0).group_by(size_from=size).agg(
    size_to=started.max(), waves=pl.len(), orchestrator=pl.col("orchestratorCost").sum() / started.sum(), whole=pl.col("cost").sum() / started.sum(),
).sort("size_from"))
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
