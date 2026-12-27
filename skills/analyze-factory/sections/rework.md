# Rework and quality

What was done again, and whether it was worth it. Read this section before you propose any saving.

**Look at**
```bash
# Extra rounds by period and cause: count, those with a known cost, dollars
jq -r '.summary as $s | (.measures | map({key: .wave, value: .startedAt}) | from_entries) as $began
  | [.taskTimes[] | $began[.wave] as $b | select($b != null and $b >= $s.baselineFrom) | .rounds[] | . + {p: (if $b >= $s.from then "recent" else "before" end)} | select(.cause != "start")]
  | group_by([.p, .cause])[] | [.[0].p, .[0].cause, length, (map(select(.cost != null)) | length), (map(.cost // 0) | add | round)] | @tsv' insights.json
# Review verdicts, and findings whose file the next round changed (only where git still has the reviewed tree)
jq -c 'map(select(.reviewer)) | group_by(.period)[] | {period: .[0].period, approved: map(.reviewer.reviews.approved) | add, rejected: map(.reviewer.reviews.rejected) | add
  } + (map(.reviewer.changeFindings | select(.ledToChange != null)) | {findings: map(.total) | add, ledToChange: map(.ledToChange) | add})' agents.json
# Failed gate runs by kind, all time
jq -c '.runtime.total.gates | map_values({runs, failed})' insights.json
# Reviews by what they looked at, all time
jq -c '[.measures[].reviews[]] | group_by(.scope) | map({scope: .[0].scope, count: map(.count) | add, cost: map(.cost // 0) | add})' insights.json
```

**Read it**
- `gates` rounds: checks the agent could have run itself. `review`: real defects or unclear tasks. `conflict`: tasks that touch the same files, `planning.md`
- `retry` rounds are often the provider, not the work: compare with `jq -c '.errors.byKind' insights.json`
- Whether a rejection was worth it: read its findings, no figure says it

**Misleads**
- `sentBackShare` and "sent back" count map rounds: above 80 % looks alarming and is mostly cheap map upkeep. Split by cause
- `discarded` leaves map and conflict rounds out, so it is not all rework
- Map upkeep moved: since `factory-lean` scouts update the map once per wave, and a `map` round only asks for a missing file header. Fewer map rounds with more scout cost is no saving
- Rounds have a cost only in newer waves, none before 2026-12-20: their rise in dollars is unknown
- Review scopes are recorded only since `factory-lean`, `unknown` before
- `ledToChange` covers only blocker and major findings of rejected task reviews, and means only that the next round changed a file the finding names. After a rejection that is nearly certain, so it does not prove the review's worth
- Fewer rejections can mean a weaker review, not better code

**Baselines** (recent waves)
- Rounds of 1,765 tasks: map 1,310 ($161 where known), gates 122, retry 110, review 44, conflict 36
- Reviews: 886 approved, 103 rejected (10 %, 5 % before). The next round changed the named file for 66 of 69 findings, 72 of 82 before
- Over 72 h from 2026-12-23T23:20Z: 35 repeat reviews of approved work cost $149, all approved again (*one-off*)

**Quality limits set by the user for `factory-lean`:** propose undoing the responsible change when more than 29 % of first reviews are rejected, more than 13 % of landings fail, or a shortened review missed a major bug. No command here counts first reviews or recent landings alone: the figures above hold all of them. With few waves look at each case, 13 % of 30 landings are 4

**Code** (`packages/agent-factory/src/`): `task/pipeline.ts` (what opens a round), `task/gates.ts`, `task/reviewer.ts`, `wave/review-each.ts`, `wave/wave-review.ts`, `task/map-gaps.ts` and `wave/wave-map-update.ts`, `stats/insights-task-times.ts` (discarded)
