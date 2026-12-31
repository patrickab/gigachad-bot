# Tool use

A tool costs twice: its result stays in the context of every later turn, and each call is usually one more turn.

Two sources: `toolCalls` holds one row per call and answers most questions, `agents` holds totals per agent and joins with waves and tasks.

**Judge the calls** (part of every round)
```python
calls = toolCalls.filter(pl.col("role") != "user", pl.col("period").is_not_null())
failed = ~pl.col("outcome").is_in(["ok", "no_result", "probe", "command_exit"])
# Dearest tools per role, against the weeks before: more failures, slower, larger?
print(calls.group_by("role", "tool", "period").agg(calls=pl.len(), failed_pct=100 * failed.mean(),
        p95_s=pl.col("durationMs").quantile(0.95) / 1000, tokens_p95=pl.col("resultTokens").quantile(0.95), cost=pl.col("cost").sum())
    .sort("cost", descending=True).collect()
    .pivot("period", index=["role", "tool"], values=["calls", "failed_pct", "p95_s", "tokens_p95", "cost"]).head(15))
# Why calls fail, and how long agents need until the tool works again
print(calls.filter(failed).group_by("tool", "outcome").agg(calls=pl.len(), never_recovered=pl.col("callsToRecovery").is_null().sum(),
        calls_to_recovery=pl.col("callsToRecovery").mean(), agents=pl.col("session").n_unique())
    .sort("calls", descending=True).head(15).collect())
# The same call with the same result again
print(calls.filter("isUnchanged").group_by("role", "tool").agg(calls=pl.len(), cost=pl.col("cost").sum())
    .sort("calls", descending=True).head(8).collect())
# What shell commands are for
print(calls.filter(pl.col("tool") == "bash").group_by("commandKind")
    .agg(calls=pl.len(), hours=pl.col("durationMs").sum() / 3.6e6, cost=pl.col("cost").sum()).sort("cost", descending=True).collect())
```
```python
# The calls behind something odd, with what was asked and the failure's text: change the filter
odd = toolCalls.filter(pl.col("role") == "scout", pl.col("tool") == "map_read").sort("cost", descending=True).head(8)
print(odd.join(toolCallTexts.select("session", "call", "arguments", "failure"), on=["session", "call"], how="left")
    .select("session", "call", "resultTokens", "requestsInContext", "cost", "arguments", "failure").collect())
```

- Open the original behind anything odd with `show_call`, below

**Look for waste** (part of every round, also when every figure above looks normal)
```python
recent = toolCalls.filter(pl.col("role") != "user", pl.col("period") == "recent", pl.col("parentCall").is_null())
shown = ["tool", "role", "session", "call", "resultTokens", "requestsInContext", "cost"]
# The dearest calls, at most three per tool
print(recent.sort("cost", descending=True).group_by("tool", maintain_order=True).head(3).select(shown)
    .sort("cost", descending=True).head(20).collect())
# Ten calls of each tool that matters, from the cheapest to the dearest
by_cost = recent.group_by("tool").agg(calls=pl.len(), cost=pl.col("cost").sum()).sort("cost", descending=True).collect()
main_tools = by_cost.filter(pl.col("cost").cum_sum().shift(1, fill_value=0) < 0.95 * pl.col("cost").sum())
print(main_tools)
sample = spread(recent.filter(pl.col("tool").is_in(main_tools["tool"].implode())), 10).select(shown)
print(sample)
# Arguments, result and the agent's next message of each: one tool at a time, all in one block, as every new process lists the session files again
for session, call in sample.filter(pl.col("tool") == "bash").select("session", "call").iter_rows():
    show_call(session, call)
```
```python
# Did a release of the factory change a tool? One row per release, oldest first: change role and tool
print(toolCalls.filter(pl.col("role") == "scout", pl.col("tool") == "map_read").drop_nulls("launchRelease").group_by("launchRelease")
    .agg(since=pl.col("at").min(), calls=pl.len(), tokens=pl.col("resultTokens").mean(), cost=pl.col("cost").mean(),
        failed_pct=100 * (~pl.col("outcome").is_in(["ok", "no_result", "probe", "command_exit"])).mean())
    .filter(pl.col("calls") >= 30).sort("since").tail(12).collect())
```
- Open every sampled call with `show_call`. An average hides a tool that always returns twice what is needed: only the original shows it
- Judge each one: what was the agent's goal, did all of the result serve it, and would a filter, a smaller range, a batch or another tool have reached it for less?
- **An improvement goes to the user first**, as a decision with its evidence: the call, what was wasted, the change you propose and the estimated saving. Implement none before the user agreed
- Nothing to improve: do not raise it with the user. A line in the round's analysis is enough

**Write it down**
- Write what you found under the heading `## Tool calls` of the round's analysis, also when nothing was odd. **This heading releases output for deletion**: the [clean-up](../../../perf/README.md#removing-old-tool-output) then empties every factory session that last changed before the report's time and belongs to no open work
- Name there the full id of each session behind an oddity you could not explain, and no other: those stay whole for 30 days

**Columns of a call** (`perf/tool_calls.py`)
- `outcome`: `ok`, `no_result`, `probe`, `command_exit`, or the kind of failure: `refused`, `timeout`, `aborted`, `invalid_arguments`, `stale_edit`, `not_found`, `error`
- `requestsInContext`: how many model requests read the result. `cost` is that of writing the call and of all these reads, an estimate that takes every read after the first for a cache hit: true costs are higher where the cache expired
- `callsToRecovery`: calls until the same tool succeeded, null when it never did. `lookups`: how often a pruned result was asked for again
- `supervisorType` and `supervisorId`: who started the agent, a `wave`, `plan`, `workspace`, `task` or `session`. A coder's is its own task, the orchestrator above it is that of `wave`. `originSession`: the user's session behind the work
- `launchRelease`: the factory's commit that ran the agent at the time of the call, known since 2026-12-15. `release` is always null here
- Every link rests on an exact match and is null without one. Most scouts have no `wave`: a session or a plan started them
- `parentCall`: made by a `codemode` script. Its result never reached the model, so it has no size and no cost
- `role` is `user` for the sessions of the user and all that are not recognized as the factory's, `task` what the agent worked for as its session is named
- Sessions are read in the order of their file: in one with several branches `requestsInContext` is too high

**Totals per agent**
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
- `agents` keeps the figures from before a session was emptied. `factory insights` and `plans.report` read the session itself: for an emptied one they show too few result tokens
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

**Code** (`packages/agent-factory/src/`): `actions/agent-tools.ts` (the tools), `actions/map-tools.ts`, `actions/factory-tool.ts`, `task/review-browser.ts`, `agents/tool-failures.ts` (what counts as a failure), `agents/session-figures.ts` (the counts). The rows per call: `perf/tool_calls.py`, their links: `perf/session_links.py`
