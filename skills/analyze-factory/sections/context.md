# Context and cache

Every turn sends the whole context again, so cost is about context size times turns. Cache reads are cheap each and still the largest token count.

**Look at**
```bash
# Launch context per role, all time: launches, characters per launch and what they consist of
jq -r '.context | to_entries[] | select(.value.launch) | .value.launch as $l
  | [.key, $l.launches, (($l.chars | add) / $l.launches | round), ($l.share | map_values(. * 100 | round) | tojson)] | @tsv' insights.json
# Per role and period: agents, cache share, median peak context, cache writes per turn
jq -r 'map(select(.figures)) | group_by([.role, .period])[]
  | [.[0].role, .[0].period, length, ((map(.figures.input.cacheRead) | add) / (map(.figures.input.total) | add) * 100 | round),
     (map(.figures.peakContext) | sort | .[length / 2 | floor]), ((map(.figures.input.cacheWrite) | add) / ([(map(.figures.turns) | add), 1] | max) | round)] | @tsv' agents.json
# What a role gets of the map at launch
factory map.agentView '{"repo":"'$HOME'/git/gigachad-bot","role":"coder"}' --json | jq -c '{alwaysTokens, onDemandTokens, always: [.parts[] | select(.kind == "always") | {name, tokens}]}'
# Expired caches and their extra cost: name a plan of the period you look at
factory plans.report '{"plan":"gigachad-bot/factory-lean"}' --json | jq -c '{cost, cache, coldResumes}'
```

**Read it**
- The system prompt is sent on every launch of every agent: a line removed there counts more than one in a brief
- A falling cache share: something early in the context changes between turns, or the cache expired while the agent waited (`coldResumes`)
- A high peak with few turns: large tool results, `tools.md`. A high peak with many turns: the agent never drops what it finished

**Misleads**
- `uncached` in the text is nearly 0 and leaves out **cache writes**, which cost more than plain input. Use the cache writes of the second command
- `context` in the insights covers all time, also launches before a prompt changed. For now, read a new wave: `factory insights '{"wave":"<tag>"}'`
- `onDemandTokens` of the map view is every directory together. No agent loads that
- The launch figures are characters, the map view's are tokens (characters / 4)

**Baselines** (recent waves)
- Cache writes per turn of an orchestrator: 22k, 9k before. Why is not settled: expired caches and large sync notices are guesses
- Cache share: coder 95 %, reviewer 97 %, orchestrator 86 % (92 % before)
- Median peak context: orchestrator 217k tokens (128k before), reviewer 145k (48k), coder 115k (55k)
- Map at launch: 7.2k tokens for every role since agents start with directories only. Before, the index with files was about 249,000 characters for an orchestrator (*one-off*)
- `factory-lean`: 7 expired orchestrator caches cost $5.40 of $87

**Code** (`packages/agent-factory/`): `src/agents/context-launcher.ts` and `agent-roles.ts` (what a role gets, in which order), `src/agents/prompts.ts`, `protocol/` and `agents/<role>.md` at the repository's root (the texts), `src/agents/context-map.ts` (map), `src/stats/cold-resumes.ts`. The owner's prompt files per role: `prompts` in `~/.pi/agent/factory/agents.yaml`
