# Tool use

A tool costs twice: its result stays in the context of every later turn, and each call is usually one more turn.

**Look at**
```python
# Per role and tool, the six with the most result tokens: calls and result tokens per agent, before and recent
measured = agents.drop_nulls(["period", "figures"]).with_columns(of_period=pl.len().over("role", "period"))
uses = measured.select("role", "period", "of_period", use=field("figures.tools")).explode("use").drop_nulls("use")
per_agent = uses.group_by("role", "period", tool=field("use.tool")).agg(
    calls=field("use.calls").sum() / pl.col("of_period").first(), tokens=field("use.inTokens").sum() / pl.col("of_period").first())
print(per_agent.sort("period").pivot("period", index=["role", "tool"], values=["calls", "tokens"]).fill_null(0)
    .sort("role", "tokens_recent", descending=[False, True]).group_by("role", maintain_order=True).head(6))
```
```bash
# Failed calls by tool and role, all time
factory insights --json | jq -r '.failures[:8][] | [.tool, .failures, (.byRole | tojson)] | @tsv'
# The errors themselves: name a plan of the period you look at
factory plans.report '{"plan":"gigachad-bot/factory-lean"}' --json |
  jq -r '.toolFailures[] | .role as $r | .failures[] | [$r, .tool, (.error | gsub("\\s+"; " ") | .[:120])] | @tsv' | sort | uniq -c | sort -rn | head -20
```

**Read it**
- Many calls with small results: batching saves turns. Few calls with large results: shorten the result
- The same error many times: the tool's description or the prompt is wrong, not the agents
- Weigh a result by when it came: 10k tokens in turn 3 of 50 are read 47 times

**Misleads**
- A bash command that ran and exited non-zero is a result, not a failure. A grep without a match is a probe, counted apart
- A failed call is cheap by itself. Count it only when it cost a turn or misled the agent
- Shares hide size: a tool's share falls when another grows. Compare tokens per agent
- Averages hide two kinds of reviewer: half never open a browser. Split them with step 4 of `cost.md`
- `add_task` and `hashline_edit` are names of older releases

**Baselines** (recent waves, per agent)
- Reviewer: 95 browser calls on average over all, about 186 for those that use it. 6.1 failed calls, most of them `browser`. `factory-lean` lets one call run several browser steps: the count should fall
- Orchestrator: 42 bash calls, 61 % of its tool results. 3.2 failed calls, most of them bash and `factory`
- Coder: 19 bash calls, 57 % of its tool results, `map_read` 25 % (4 % before)
- Shell guard: of 391 checked refusals 374 were wrong (*one-off*). The user had it removed, do not bring it back

**Code** (`packages/agent-factory/src/`): `actions/agent-tools.ts` (the tools), `actions/map-tools.ts`, `actions/factory-tool.ts`, `task/review-browser.ts`, `agents/tool-failures.ts` (what counts as a failure), `agents/session-figures.ts` (the counts)
