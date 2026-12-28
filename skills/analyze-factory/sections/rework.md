# Rework and quality

What was done again, and whether it was worth it. Read this section before you propose any saving.

**Look at**
```python
# Extra rounds by period and cause: count, those with a known cost, dollars
rounds = tasks.drop_nulls("period").select("period", "rounds").explode("rounds").drop_nulls("rounds")
print(rounds.group_by("period", cause=field("rounds.cause")).agg(
    pl.len(), cost_known=field("rounds.cost").count(), cost=field("rounds.cost").sum(),
).filter(pl.col("cause") != "start").sort("period", "cause"))
# Review verdicts, and findings whose file the next round changed (only where git still has the reviewed tree)
led_to_change = field("reviewer.changeFindings.ledToChange")
print(agents.drop_nulls(["period", "reviewer"]).group_by("period").agg(
    approved=field("reviewer.reviews.approved").sum(), rejected=field("reviewer.reviews.rejected").sum(),
    findings=field("reviewer.changeFindings.total").filter(led_to_change.is_not_null()).sum(), led_to_change=led_to_change.sum(),
).sort("period"))
# Failed gate runs by kind, all time
print(gates.group_by("kind").agg(pl.len(), failed=(pl.col("outcome") == "failed").sum()).sort("kind"))
# Reviews by what they looked at, all time
print(reviews.group_by("scope").agg(pl.len(), cost=field("usage.cost").sum()).sort("scope"))
```

**Read it**
- `gates` rounds: checks the agent could have run itself. `review`: real defects or unclear tasks. `conflict`: tasks that touch the same files, `planning.md`
- `retry` rounds are often the provider, not the work: compare with `factory insights --json | jq -c '.errors.byKind'`
- Whether a rejection was worth it: what became of its findings, [reviews.md](reviews.md)

**Misleads**
- `sentBackShare` and "sent back" count map rounds: above 80 % looks alarming and is mostly cheap map upkeep. Split by cause
- `discarded` leaves map and conflict rounds out, so it is not all rework
- Map upkeep moved: since `factory-lean` scouts update the map once per wave, and a `map` round only asks for a missing file header. Fewer map rounds with more scout cost is no saving
- Rounds have a cost only in newer waves, none before 2026-12-20: their rise in dollars is unknown
- Review scopes are recorded only since `factory-lean`, null before
- `ledToChange` covers only critical and high findings of rejected task reviews, and means only that the next round changed a file the finding names. After a rejection that is nearly certain, so it does not prove the review's worth. What the author answered and the next reviewer said of it is in [reviews.md](reviews.md)
- Fewer rejections can mean a weaker review, not better code

**Baselines** (recent waves)
- Rounds of 1,765 tasks: map 1,310 ($161 where known), gates 122, retry 110, review 44, conflict 36
- Reviews: 886 approved, 103 rejected (10 %, 5 % before). The next round changed the named file for 66 of 69 findings, 72 of 82 before
- Over 72 h from 2026-12-23T23:20Z: 35 repeat reviews of approved work cost $149, all approved again (*one-off*)

**Quality limits set by the user for `factory-lean`:** propose undoing the responsible change when more than 29 % of first reviews are rejected, more than 13 % of landings fail, or a shortened review missed a major bug. No command here counts first reviews or recent landings alone: the figures above hold all of them. With few waves look at each case, 13 % of 30 landings are 4

**Code** (`packages/agent-factory/src/`): `task/pipeline.ts` (what opens a round), `task/gates.ts`, `task/reviewer.ts`, `wave/review-each.ts`, `wave/wave-review.ts`, `task/map-gaps.ts` and `wave/wave-map-update.ts`, `stats/insights-task-times.ts` (discarded)
