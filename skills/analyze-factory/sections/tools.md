# Tool use

A tool costs twice: its result stays in the context of every later turn, and each call is usually one more turn.

**Look at**
```bash
# Per role and tool, the six with the most result tokens: calls and result tokens per agent, before and recent
jq -r '["role", "tool", "calls before", "recent", "tokens before", "recent"],
  (map(select(.figures)) | group_by(.role)[] | .[0].role as $role
   | (group_by(.period) | map({key: .[0].period, value: length}) | from_entries) as $n
   | [.[] | .period as $p | .figures.tools | to_entries[] | . + {p: $p}] | group_by(.key)
   | map({tool: .[0].key} + ([("before", "recent") as $p | {($p): (map(select(.p == $p)) | {calls: ((map(.value.calls) | add // 0) / ($n[$p] // 1)), tokens: ((map(.value.inTokens) | add // 0) / ($n[$p] // 1))})}] | add))
   | sort_by(-.recent.tokens)[:6][] | [$role, .tool, (.before.calls * 10 | round / 10), (.recent.calls * 10 | round / 10), (.before.tokens | round), (.recent.tokens | round)])
  | @tsv' agents.json | column -t -s "$(printf '\t')"
# Failed calls by tool and role, all time
jq -r '.failures[:8][] | [.tool, .failures, (.byRole | tojson)] | @tsv' insights.json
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
