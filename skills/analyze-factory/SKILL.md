---
name: analyze-factory
description: How to find where the agent factory wastes tokens, money and time, from the figures it already records (stored factory records, `factory insights`, plan reports, map views). Read it before you analyze, judge or try to lower the cost, context or run time of factory waves, tasks or agents, or judge the quality of reviews or of their translations for the user. Read it also to find the goal, agents and recorded decisions behind a commit or a line of code.
---

# Analyzing the agent factory

The factory records what every agent of a wave cost, read, wrote and waited for. This skill says where a figure is, how to read it and what misleads. `factory <action> --help` is the reference for every field.

The user's first rule: quality of the software is not negotiable. Judge by **cost per merged task**, and never propose a saving without the quality figures of [sections/rework.md](sections/rework.md) beside it.

## A round

These steps hold for a round, an evaluation of the area as a whole such as a weekly one, not for every small question this skill is read for. Terms, verdicts and the form of an entry: [.docs/evaluation.md](../../.docs/evaluation.md).

1. At the start: read [open-measurements.md](open-measurements.md)
2. Answer each entry that is answerable by now, and close it with its result and verdict
3. Judge the tool calls as [sections/tools.md](sections/tools.md) says. The report gets the heading `## Tool calls`, also when nothing was odd: the clean-up of old tool output waits for it
4. At the end: add there what a later round has to measure. The report holds no list of its own for the next round, it links there

## Get the data

The figures lie on this machine as Parquet, one row per finished wave, task, agent, review, gate run and message and per tool call of any session, kept for good (`perf/README.md`, "Factory records"). So do the prompts, patches and findings of reviews and the translations of them. Start at the root of a gigachad-bot checkout: bring them up to date, see what space they take, then what stands out.

```bash
uv run python -m perf.factory_export
PYTHONPATH=skills/analyze-factory uv run python - <<'EOF'
from frames import *
from perf.factory_records import sizes
print(sizes(), sizes().select(pl.col("bytes", "bytes_per_week").sum()))
print(waves.group_by("release").agg(pl.len(), newest=pl.col("at").max()).sort("newest"))
EOF
factory insights | sed '/^By role:/,$d'     # totals and what stands out
```

- A line `Skipped ...` names what this run left as it was, such as an action the installed factory release does not know. Those records then end at their `newest_at`. By hand it always skips `workspace_rounds` and `translations`, unless `GIGACHAD_DATABASE_URL` is set: the backend's hourly export stores them
- `bytes_per_week` is null for a table that reaches back less than 4 weeks: the sum then leaves its growth out
- Run each `python` block of the sections the same way: in that heredoc, after `from frames import *`. [frames.py](frames.py) gives `waves`, `tasks`, `agents`, `reviews`, `gates` and `messages` with the `period` of their wave, and `periodMerged`, the merged tasks of that period. `allReviews` and `findings` are for [sections/reviews.md](sections/reviews.md), the lazy `toolCalls` and `toolCallTexts` for [sections/tools.md](sections/tools.md)
- The columns are declared in `perf/factory_records.py` and `perf/review_records.py`, their meaning in `packages/agent-factory/src/answers.ts`
- The records also grow in git, which `sizes` does not see: every state of the code a review judged is kept by a ref. Run this in each repository the factory reviews. It prints the number of kept states, then what git holds for them alone, compressed:

  ```bash
  git for-each-ref refs/factory/reviewed/ | wc -l
  comm -23 <(git rev-list --objects --no-object-names --glob='refs/factory/reviewed/*' | sort -u) \
    <(git rev-list --objects --no-object-names --exclude='refs/factory/reviewed/*' --all | sort -u) |
    git cat-file --batch-check='%(objectsize:disk)' | awk '{bytes += $1} END {print NR " objects, " bytes + 0 " bytes"}'
  ```

  `git rev-list --disk-usage` with `--not` is no short cut: it counts what branches hold too, 43 MB instead of 0.26 MB for 300 states
- `insights` prints about 250 KB as text and 8 MB as JSON: always cut it down in the same command, as the `bash` blocks do
- **recent** is the waves begun in the last 7 days, **before** the 28 days ahead of them. What stands out compares the two and names the figure that moved, never the cause
- One wave or plan: `factory insights '{"wave":"<plan>/<specification>"}'`, `factory plans.report '{"plan":"<repo>/<plan>"}'`. Their text is short enough to read whole

## The map-use log

Which agent read which folder or file of the repository map, at which level, in which run, and what its brief already held. It is not among the records above: the factory writes it as JSON lines while agents run, one line per folder or file. The command that reads all files at once is in [sections/context.md](sections/context.md).

| Work | File |
|---|---|
| With a plan that has a store folder | `<memory store>/<repo>/<plan>/run/map-use.jsonl`, the store being `$MEMORY_STORE_ROOT`, else `~/.pi/memory_store` |
| Everything else | `~/.pi/agent/factory/map-use/<UTC day>.jsonl` |

- A line: `at`, `by` (the role, or `supervisor`) and `data`
- `data.kind`: `delivered` (the launch context held the view) or `read` (loaded with `map_read`). `write` and `note` lines record writes to the map
- `data.target` (`directory` or `file`), `data.path` (from the repository root, `""` is the root), `data.state` of the shown text (`current`, `check`, `stale`, `none`)
- `data.level`: `short` (one line for a file, a folder with one line per own file), `reduced` (all written text), `full` (plus imports and interfaces), `usage` (who uses an export, which tests load a file)
- `data.session` is the agent's own, as in `agents`. `data.run` is what it works for: the task (coder, documenter), the wave (orchestrator, reviewer), the workspace (its reviewer), the scout (scout), the plan's store (architect), `""` for a supervisor
- The index of all folders has no line; read with its files, it is one `short` line for the folder it starts at. A `map_read` answer in parts has its lines for the first part, an unknown path none
- Lines of older releases hold `data.directory` and `data.overview` instead of `target`, `path` and `state`, and no level or run

## Pick the section

| The concern | Section |
|---|---|
| Cost rose, which role or model costs most | [sections/cost.md](sections/cost.md) |
| Prompt size, map, cache, context that grows | [sections/context.md](sections/context.md) |
| Tool calls: cost, size, duration, failures, repeats | [sections/tools.md](sections/tools.md) |
| Rounds, rejections, discarded work, quality | [sections/rework.md](sections/rework.md) |
| Whether reviews find what matters and their translations are right, what is kept to run them again | [sections/reviews.md](sections/reviews.md) |
| Orchestrators: share, wake-ups, relays | [sections/orchestration.md](sections/orchestration.md) |
| How specifications are cut: size, chains, parallelism | [sections/planning.md](sections/planning.md) |
| Where wall time goes, queues, gates | [sections/waiting.md](sections/waiting.md) |
| Whether agents' messages arrive and get answers, what direct messages between coders and reviewers go with | [sections/messages.md](sections/messages.md) |

"Why did the cost per merged task rise?" starts in `cost.md`, which names the section to go on with.

## Traps in every section

- **Not in these figures:** running waves, tasks outside waves, the supervisor's own session, explorations started from a chat. Scouts are known to be undercounted: transcripts gave about $1,110 for 3 days in December 2026, the factory $138 for all time. The cause is not settled
- **Null is unknown, not 0.** Newer figures exist only for newer waves, and polars leaves null out of a sum or mean without a word. State how many tasks or waves a figure covers: `pl.col(...).count()` counts the rows that know it
- **Rows of several factory releases.** `release` is the release that computed a row, null for a checkout; `launchRelease` is the one that ran the wave. A new release computes all waves again that the factory still holds, forgotten ones keep the older definition: when `release` differs between two sides, a figure can differ by definition alone
- **Gate runs outside waves.** `gates` holds the runs `insights` counts: those of waves with run facts and of plans. `scan(GATES)` also has those of neither and of running waves. `aborted` is a killed run or a broken environment, not a failure
- **Waves differ in their work.** Compare at least 30 waves a side and say what kind of tasks each side held. Split by model where both sides have it. After a model switch they do not: then model and time cannot be told apart, say so
- **`master` is not what runs.** Run `factory release.status` inside the repository: it names the running release and since when. Every promotion resets that time, so for an older change take the first wave it launched: `factory insights '{"split":"<commit>"}'` prints it
- **Old sessions lost their tool output** ([perf/README.md](../../perf/README.md#removing-old-tool-output)): what was asked and why a call failed is in `toolCallTexts`, the output itself is gone
- **Costs are computed** from the prices per token the sessions recorded, not from a bill. Tokens of tool arguments and results are estimates (characters / 4)

## From a commit or a line to its agents

**Line to commit.** A target holds a clean history, so plain `git blame` names the goal's commit, or the one commit of a wave, task or chat. `export GIT_REPLACE_REF_BASE=refs/factory/landed/` adds the original commits to what git sees. After a plan with goal commits, `git blame` and `git log -- <file>` still stop at those: use the record's `originals`.

**Commit to record.** One line per commit that landed (fields: `packages/agent-factory/src/base/landed-commits.ts`):

```bash
jq -c --arg c <hash> 'select(.commit | startswith($c))' ~/.pi/agent/factory/landed-commits.jsonl
git log --no-walk --format='%h %s' -S'<text of the line>' <originals> -- <file>   # which original commit added it
```

The record of kind `plan` holds no agents: take the record of the goal commit.

**Record to agents and decisions.** A wave's id, or its tag, answers `waves.get`. `.wave.tasks[].merged` is the original commit of a task. `<plan>` below is `<repository's dir name>/<plan name>`, the record's `plan`.

| Wanted | Where |
|---|---|
| Goal's text | `factory graph.goal '{"goal":"<goals[]>"}'`, run in the repository |
| Orchestrator's decisions, with reasons | `memory-store read <plan> run/contract/wave-<tag, "/" as "-">/decisions` |
| Orchestrator's session | `jq -r '.[][]' ~/.pi/agent/factory/waves/<wave id>/orchestrator/thread.json`, then `find ~/.pi/agent/sessions -name '*_<that id>.jsonl'` |
| Coder's hand-overs: decisions, deviations | `factory tasks.timeline '{"id":"<coders[].task>"}' --json \| jq -r '(.data//.).entries[] \| select(.kind=="coder").data.text'` |
| Coder's session, `task` null (chat) | `find ~/.pi/agent -name '*<coders[].session>.jsonl'` |

`tasks.get` shows the last hand-over only, which can be that of a late round such as a map update. A wave or task removed from the factory (`waves.remove`) answers nothing.

**Commits without a record** landed before it existed. Many name their wave in the message:

- `Wave: <tag>`: `factory waves.get '{"id":"<tag>"}'`, then the table above
- `Commits: <ref>`: the original commits. `git blame <ref> -- <file>` works on it. They are `<base>..<ref>`, with `<base>` from `jq -r .state.declaration.base ~/.pi/agent/factory/waves/<wave id>/wave.fold`; `<commit>^..<ref>` can list thousands, as the refs may predate a rewrite of the history
- Neither line: the way ends at the commit

## Report

Begin with the size and growth of the records:

- The space the tables take and their growth per week, as `sizes` says, naming the tables whose growth is unknown. `review_texts` is nearly all of it: 29 MB for the 961 reviews of the 7 days to 2026-12-28. `bytes_per_week` is a mean over 4 weeks and said 10 MB then, because older reviews are fewer and partly without their prompt
- The number and bytes of the kept states in git per repository, and their growth since the last report that names them. The first report has no growth to name

Then per finding:

1. The figure before and after, its count and its period
2. The cause as far as the data shows it, and what is only assumed
3. What it would save per merged task, in dollars, and what quality figure would show harm
4. The user takes big gains with little complexity and rejects modest gains that cost much of it

Baselines in the sections are of 2026-12-27: "before" is 2026-11-22 to 2026-12-20, "recent" 2026-12-20 to 2026-12-27, nearly all on releases before `factory-lean` (running since 2026-12-27T01:36Z), which changed map updates, repeat reviews and wake-ups. Measure again before you compare. A figure marked *one-off* came from reading transcripts: no command here repeats it. When you settle something a later analysis would repeat, change the section's line instead of adding one.
