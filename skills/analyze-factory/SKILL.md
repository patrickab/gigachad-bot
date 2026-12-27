---
name: analyze-factory
description: How to find where the agent factory wastes tokens, money and time, from the figures it already records (`factory insights`, wave tables, plan reports, map views). Read it before you analyze, judge or try to lower the cost, context or run time of factory waves, tasks or agents.
---

# Analyzing the agent factory

The factory records what every agent of a wave cost, read, wrote and waited for. This skill says where a figure is, how to read it and what misleads. `factory <action> --help` is the reference for every field.

The user's first rule: quality of the software is not negotiable. Judge by **cost per merged task**, and never propose a saving without the quality figures of [sections/rework.md](sections/rework.md) beside it.

## Get the data once

`insights` prints about 250 KB as text and 8 MB as JSON: write it to files, print single sections. Models, tokens and turns per agent are only in the wave tables. Fetch both into a fresh folder: files of an earlier analysis would change the result without a word.

```bash
cd "$(mktemp -d /tmp/factory-analysis.XXXX)" && pwd && mkdir tables
factory insights --json > insights.json
factory insights > insights.txt
# The tables of the last 35 days: about 600 waves, 30 s, 11 MB
jq -r '.summary.baselineFrom as $f | .measures[] | select(.startedAt != null and .startedAt >= $f) | .wave' insights.json |
  xargs -P 6 -I{} sh -c 'factory waves.table "{\"wave\":\"{}\"}" --json > tables/{}.json || { rm -f tables/{}.json; echo "failed {}"; }'
# One row per agent of both periods, which the sections read
jq -n --slurpfile i insights.json '$i[0] as $d | ($d.measures | map({key: .wave, value: .startedAt}) | from_entries) as $began
  | [inputs | . as $t | .rows[] | . + {tag: $t.tag, wave: $t.wave, flow: $t.flow, period: (if $began[$t.wave] >= $d.summary.from then "recent" else "before" end)}]' tables/*.json > agents.json
sed '/^By role:/,$d' insights.txt     # totals and what stands out
```

- Run every command of the sections in that folder. A line `failed <wave>`: fetch that table again before you go on
- **recent** is the waves begun in the last 7 days, **before** the 28 days ahead of them. What stands out compares the two and names the figure that moved, never the cause
- One wave or plan: `factory insights '{"wave":"<plan>/<specification>"}'`, `factory plans.report '{"plan":"<repo>/<plan>"}'`. Their text is short enough to read whole

## Pick the section

| The concern | Section |
|---|---|
| Cost rose, which role or model costs most | [sections/cost.md](sections/cost.md) |
| Prompt size, map, cache, context that grows | [sections/context.md](sections/context.md) |
| Tool calls: count, size, failures | [sections/tools.md](sections/tools.md) |
| Rounds, rejections, discarded work, quality | [sections/rework.md](sections/rework.md) |
| Orchestrators: share, wake-ups, relays | [sections/orchestration.md](sections/orchestration.md) |
| How specifications are cut: size, chains, parallelism | [sections/planning.md](sections/planning.md) |
| Where wall time goes, queues, gates | [sections/waiting.md](sections/waiting.md) |

"Why did the cost per merged task rise?" starts in `cost.md`, which names the section to go on with.

## Traps in every section

- **Not in these figures:** running waves, tasks outside waves, the supervisor's own session, explorations started from a chat. Scouts are known to be undercounted: transcripts gave about $1,110 for 3 days in December 2026, the factory $138 for all time. The cause is not settled
- **Null is unknown, not 0.** Newer figures exist only for newer waves. State how many tasks or waves a figure covers
- **Waves differ in their work.** Compare at least 30 waves a side and say what kind of tasks each side held. Split by model where both sides have it. After a model switch they do not: then model and time cannot be told apart, say so
- **`master` is not what runs.** Run `factory release.status` inside the repository: it names the running release and since when. Every promotion resets that time, so for an older change take the first wave it launched: `factory insights '{"split":"<commit>"}'` prints it
- **Costs are computed** from the prices per token the sessions recorded, not from a bill. Tokens of tool arguments and results are estimates (characters / 4)

## Report

1. The figure before and after, its count and its period
2. The cause as far as the data shows it, and what is only assumed
3. What it would save per merged task, in dollars, and what quality figure would show harm
4. The user takes big gains with little complexity and rejects modest gains that cost much of it

Baselines in the sections are of 2026-12-27: "before" is 2026-11-22 to 2026-12-20, "recent" 2026-12-20 to 2026-12-27, nearly all on releases before `factory-lean` (running since 2026-12-27T01:36Z), which changed map updates, repeat reviews and wake-ups. Measure again before you compare. A figure marked *one-off* came from reading transcripts: no command here repeats it. When you settle something a later analysis would repeat, change the section's line instead of adding one.
