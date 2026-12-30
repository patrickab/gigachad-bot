# Context and cache

Every turn sends the whole context again, so cost is about context size times turns. Cache reads are cheap each and still the largest token count.

**Look at**
```python
# Launch context per role, all time: launches, characters per launch and the percent of each part
launched = agents.filter(pl.col("launches") > 0)
chars = launched.explode("launchChars").group_by("role", part=field("launchChars.part")).agg(chars=field("launchChars.chars").sum())
shares = chars.with_columns(percent=pl.col("chars") / pl.col("chars").sum().over("role") * 100).sort("part").pivot("part", index="role", values="percent")
per_launch = launched.group_by("role").agg(pl.col("launches").sum(), chars_per_launch=field("launchChars").list.eval(pl.element().struct.field("chars")).list.sum().sum() / pl.col("launches").sum())
print(per_launch.join(shares, on="role").sort("role"))
# Per role and period: agents, cache share in percent, median peak context, cache writes per turn
print(agents.drop_nulls(["period", "figures"]).group_by("role", "period").agg(
    pl.len(), cache_share=field("figures.input.cacheRead").sum() / field("figures.input.total").sum() * 100,
    peak_context=field("figures.peakContext").median(),
    writes_per_turn=field("figures.input.cacheWrite").sum() / field("figures.turns").sum(),
).sort("role", "period"))
```
```python
# Who held or read which folder or file, at which level, in which run: the map-use log (SKILL.md), all files at once
import os
from pathlib import Path

stores = Path(os.environ.get("MEMORY_STORE_ROOT") or Path.home() / ".pi/memory_store")
agent_dir = Path(os.environ.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi/agent")
files = [*stores.glob("*/*/run/map-use.jsonl"), *(agent_dir / "factory/map-use").glob("*.jsonl")]
names = ["kind", "session", "run", "target", "path", "level", "state", "directory", "overview"]
schema = {"at": pl.String, "by": pl.String, "data": pl.Struct(dict.fromkeys(names, pl.String))}
is_old = pl.col("target").is_null()  # an older release: a folder, no level, no run
uses = (
    pl.scan_ndjson(files, schema=schema, include_file_paths="file").collect().unnest("data")
    .filter(pl.col("kind").is_in(["delivered", "read"]))
    .with_columns(
        role="by",
        plan=pl.col("file").str.extract(r"([^/]+/[^/]+)/run/map-use\.jsonl$"),  # null: a day file
        target=pl.when(is_old).then(pl.lit("directory")).otherwise("target"),
        path=pl.when(is_old).then("directory").otherwise("path"),
        state=pl.when(is_old).then("overview").otherwise("state"),
        level=pl.col("level").fill_null("unknown"),
    )
    .select("at", "plan", "run", "role", "session", "kind", "target", "path", "level", "state")
    .sort("at")
)
# Per role: entries held at the start (delivered) and loaded with map_read (read), by level
print(uses.group_by("role", "kind", "target", "level").len().sort("role", "kind", "target", "level"))
# One run, agent by agent. Name a task, wave, workspace or scout id; here the newest run the log knows
run = uses.filter(pl.col("run") != "")["run"].tail(1).to_list()
print(uses.filter(pl.col("run").is_in(run)).sort("role", "session", "at").select("run", "role", "session", "kind", "target", "path", "level", "state"))
```
```bash
# What a role gets of the map at launch
factory map.agentView '{"repo":"'$HOME'/git/gigachad-bot","role":"coder"}' --json | jq -c '{alwaysTokens, onDemandTokens, always: [.parts[] | select(.kind == "always") | {name, tokens}]}'
# Expired caches and their extra cost: name a plan of the period you look at
factory plans.report '{"plan":"gigachad-bot/factory-lean"}' --json | jq -c '{cost, cache, coldResumes}'
```

**Read it**
- The system prompt is sent on every launch of every agent: a line removed there counts more than one in a brief
- A falling cache share: something early in the context changes between turns, or the cache expired while the agent waited (`coldResumes`)
- A high peak with few turns: large tool results, `tools.md`. A high peak with many turns: the agent never drops what it finished
- A `read` of a path the same session already held as `delivered`: the same level or a lower one is a wasted call, a higher one says the brief held too little

**Misleads**
- `uncached` in the text is nearly 0 and leaves out **cache writes**, which cost more than plain input. Use the cache writes of the second command
- The launch context covers all time, also launches before a prompt changed. For now, filter `agents` by `startedAt`
- `onDemandTokens` of the map view is every directory together, with a line per file. The architect alone holds them all, without those lines
- The launch figures are characters, the map view's are tokens (characters / 4)
- The map-use log counts views, not their size. `unknown` is a line of an older release: it holds no run, and by role it is comparable with no level

**Baselines** (recent waves)
- Cache writes per turn of an orchestrator: 22k, 9k before. Why is not settled: expired caches and large sync notices are guesses
- Cache share: coder 95 %, reviewer 97 %, orchestrator 86 % (92 % before)
- Median peak context: orchestrator 217k tokens (128k before), reviewer 145k (48k), coder 115k (55k)
- Map at launch (characters / 4, this repository with 281 mapped folders, *one-off*): index 9.5k for every role; with the views, coder of 11 files 30k, orchestrator 17k, scout of 8 folders 16k, reviewer 34k (12 files) to 98k (105 files), architect 126k
- `factory-lean`: 7 expired orchestrator caches cost $5.40 of $87

**Code** (`packages/agent-factory/`; what each role gets of the map: `.docs/initial_context.md`): `src/agents/context-launcher.ts` and `agent-roles.ts` (what a role gets, in which order), `src/agents/prompts.ts`, `protocol/` and `agents/<role>.md` at the repository's root (the texts), `src/agents/context-map.ts` (map), `src/stats/cold-resumes.ts`. The owner's prompt files per role: `prompts` in `~/.pi/agent/factory/agents.yaml`
