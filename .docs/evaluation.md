# Evaluation standard

What every evaluation of an area uses, such as of performance or of the agent factory: shared terms, open measurements and the duties of a round. A round is an evaluation of an area as a whole, such as a weekly one. Small questions an area's skill is read for are no round.

## Terms

| Term | Means |
|---|---|
| Record | One stored fact or figure of one event or thing, written once by its owner |
| Figure | A value computed from records, always with its count and period. null is unknown, never 0, and the count says how many records are known |
| Baseline | A figure a later one is compared with, with how it was counted |
| Open measurement | A question only later records can answer, in the form below |
| Verdict | What follows from a comparison: `keep`, `revert` or `hold`. `hold`: too few records or no clear difference, so it is measured again or left to the user |

## Areas

| Area | Skill | Open measurements | Records |
|---|---|---|---|
| Performance | [analyze-performance](../skills/analyze-performance/SKILL.md) | [open-measurements.md](../skills/analyze-performance/open-measurements.md) | `perf.store`: [perf/README.md](../perf/README.md) |
| Agent factory | [analyze-factory](../skills/analyze-factory/SKILL.md) | [open-measurements.md](../skills/analyze-factory/open-measurements.md) | `perf.factory_records`, and `perf.review_records` for reviews and translations: [perf/README.md, "Factory records"](../perf/README.md#factory-records) |

- An area has exactly this one place for its open measurements: `skills/analyze-<area>/open-measurements.md`
- Reports and skill sections link to it and repeat no entry
- Whoever needs a place that does not exist yet creates it, in the form below
- A new area adds its row here, and its `SKILL.md` states the duties of a round

## Form of an open measurement

```markdown
## <the question, ending in ?>

- State: open | closed
- Count: <the command or query, or where it stands; anyone can repeat it and get the same figure>
- Baseline: <value, count, period> | unknown: <why>
- Answerable from: <date, or the count of records it needs>
- Result: <empty while open; then value, count, period, the verdict and the report's date>
```

- The five lines are always there, in this order
- A longer baseline or query stands as a table or code block below them
- An unknown baseline is written as unknown, never left out
- Still too few records when `Answerable from` is reached: the entry stays open and gets a later `Answerable from`
- A question that judges no change, such as one for a missing baseline, closes without a verdict
- A closed entry stays, below the open ones, and is not reopened: a new question is a new entry

## Duties of a round

Each area's `SKILL.md` states them, so a round needs only the name of its skill:

1. At the start: read the area's open measurements
2. Answer each that is answerable by now, and close it with its result and verdict
3. At the end: add what a later round has to measure. A report holds no list of its own for the next round, it links to the area's open measurements
