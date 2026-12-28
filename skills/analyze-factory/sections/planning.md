# Planning quality

How well a specification was cut into tasks shows in chains, conflicts and coders without work.

**Look at**
```python
# Per period, medians of the waves with an orchestrator: tasks cut, longest chain, coders running, tasks free
cut = agents.join(waves.select("wave", "flow"), on="wave").select(
    "period", "tag", tasks_cut=field("orchestrator.tasksCut"), chain=field("orchestrator.longestChain"),
    running=field("flow.coders.averageRunning"), free=field("flow.coders.averageFree"),
    chain_minutes=field("flow.longestChain.ms") / 60_000,
).drop_nulls("period").filter(pl.col("tasks_cut") > 0)
print(cut.group_by("period").agg(pl.len(), pl.col("tasks_cut", "chain", "running", "free").median()).sort("period"))
# The recent waves with the longest chains
print(cut.filter(pl.col("period") == "recent").sort("chain_minutes", descending=True, nulls_last=True).head(10))
# Median parallelism (agent time / wall time): recent waves, then all time
parallelism = waves.filter(pl.col("wallMs") > 0).select("period", effective=pl.col("agentMs") / pl.col("wallMs"))
print(parallelism.filter(pl.col("period") == "recent")["effective"].median(), parallelism["effective"].median())
```
```bash
# Specifications, dearest first: requirements, characters, tasks, rounds, dollars
factory insights --json | jq -r '[.specifications[] | select(.inputs and .cost)] | sort_by(-.cost)[:10][]
  | [.plan, .id, .inputs.requirements, .inputs.textChars, .tasks, .rounds, (.cost | round)] | @tsv'
# Decisions, deviations and open points: name a plan of the period you look at
factory plans.report '{"plan":"gigachad-bot/factory-lean"}' --json | jq -r '.summary[] | "\(.title): \(.items | length)"'
```

**Read it**
- Longest chain near the number of tasks: the wave ran one after another. Ask whether a contract could have cut the dependency
- Many tasks free and few running: a limit held them back, `waiting.md`. Few free: the cut did
- `conflict` rounds (`rework.md`): tasks side by side in the same files
- Many tasks beyond those cut at the start, or many deviations: the specification left something open

**Misleads**
- A chain can be right: a contract nobody needed costs more than waiting
- `tasksCut` counts only tasks the orchestrator added. Fix tasks from reviews and conflicts are not in it
- Specification length predicts nothing by itself, and `estimate` is free text
- A specification served by several waves, or a wave serving several, counts whole in each: do not sum them

**Baselines** (recent waves)
- Median wave with an orchestrator: 7 tasks cut, longest chain 2, 1.3 coders running while 1.9 tasks were free. 7.4 tasks started per wave, 4.1 before
- Median parallelism (agent time / wall time): 0.97 in recent waves, 0.82 for all time. A median wave gains no time from running tasks side by side, also because much of its wall time is gates
- Cost per task: $1.08 in one-task waves, $2.73 with 2 to 5 tasks, about $3.20 above

**Code** (`packages/agent-factory/`): `.docs/planning.md` (how plans, goals and waves work), `agents/{orchestrator,architect}.md` at the repository's root plus `protocol/{orchestrator,architect}.md` (how they are told to cut), `src/agents/wave-flow.ts` (chain, free, running), `src/stats/insights-specs.ts`
