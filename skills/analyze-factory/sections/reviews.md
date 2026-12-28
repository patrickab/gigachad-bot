# Quality of reviews and translations

Whether the reviews find what matters, and whether the user can rely on the plain-language version of them. The tables and their columns: `perf/README.md`, "Reviews and translations", and `perf/review_records.py`.

- A review is judged by **what became of its findings**: that is recorded
- A translation is a cheap model's short version of a workspace review for the user. Nothing records whether it was right: **a weekly sample is judged** against fixed questions
- Nothing in the repository judges a translation or runs a review or translation again. Whoever does the round does it by hand, with the records below

Bring the outcomes up to date first: a plan's point closed long after its wave ended comes only with the full export. By hand it skips a workspace's rounds and the translations, which the backend's hourly export stores.

```bash
uv run python -m perf.factory_export --all
```

## Reviews: what became of the findings

**Look at**
```python
# Per severity and model: findings, how many have an outcome, and the share of each outcome among those
of_model = findings.group_by("severity", "model").agg(found=pl.len(), known=pl.col("outcome").count())
outcomes = findings.drop_nulls("outcome").group_by("severity", "model", "outcome").agg(n=pl.len())
print(of_model.join(outcomes, on=["severity", "model"], how="left")
    .with_columns(percent=100 * pl.col("n") / pl.col("known")).sort("severity", "model", "n", descending=[False, False, True]))
# Medium findings of waves: no later review is asked about them, only their plan's list of points
print(findings.filter(pl.col("severity") == "medium", pl.col("workspace").is_null()).group_by("model", "pointState").len().sort("model", "pointState"))
# Findings per review and its cost, by model and kind of review
found = findings.group_by(id="review").agg(rejecting=(pl.col("severity") != "medium").sum(), medium=(pl.col("severity") == "medium").sum())
print(allReviews.join(found, on="id", how="left").group_by("kind", "model").agg(
    pl.len(), rejecting=pl.col("rejecting").sum() / pl.len(), medium=pl.col("medium").sum() / pl.len(), cost=field("usage.cost").mean()).sort("kind", "model"))
```
```python
# The findings that speak against the review, newest first, to be read: claim and the reason given
from perf.review_records import REVIEW_FINDINGS
against = findings.filter(pl.col("outcome").is_in(["overruled", "rejection accepted"])).sort("at", descending=True).head(20)
claims = scan(REVIEW_FINDINGS).select("review", "finding", "file", "claim", ruling=field("ruling.reason")).collect()
for row in against.join(claims, on=["review", "finding"], how="left", maintain_order="left").iter_rows(named=True):
    print(f"{row['severity']} {row['outcome']} {row['file']}\n  {row['claim']}\n  answer: {row['answerReason']}\n  ruling: {row['ruling']}")
```

**Read it**

| `outcome` | Means | Says of the finding |
|---|---|---|
| `fixed` | answered as fixed, and the next review agreed | acted on |
| `fixed, unconfirmed` | answered as fixed; no later review has agreed | nothing yet |
| `rejection accepted` | the author rejected it, the reviewer gave in | wrong or not worth it |
| `rejection not accepted` | the author rejected it, the reviewer has not agreed, nobody ruled it away | disputed |
| `overruled` | the wave's orchestrator or the workspace's user ruled that it need not be fixed, whatever the answer was | wrong or not worth it, see the reason: a user's stands in `rulings` of `WORKSPACE_ROUNDS` |
| `left open` | the author calls it valid and did not do it | right, not urgent |
| null | nobody answered it, or it was not recorded | nothing |

- The figure to follow is `rejection accepted` + `overruled` among critical and high findings with an outcome: each cost a round for nothing
- A high share there: read the claims. The same kind of claim again and again is a line of `agents/reviewer.md` to change
- `left open` on critical or high findings: the severity was too high, or a real defect was merged. Read which
- `pointState` `closed`: a later task fixed the point, or someone marked it as handled. `dropped`: called invalid or of no interest. `open`: still waiting
- Compare models only over the same kind of review and severity, each side with at least 100 known outcomes. Fewer: name the counts and the verdict `hold`

**Misleads**
- **Null is not "left open".** No finding up to 2026-12-28 has an answer, settlement or ruling: the factory did not record them yet. Never count null into a share
- `fixed` does not prove that the finding was right: following it is less work than arguing
- `rejection accepted` is the word of the same reviewer model, not of a neutral judge
- Outcomes say nothing of what a review missed. A model that reports only safe findings has the best shares: put findings per review beside them, and defects found after the merge
- Fresh reviews lack outcomes: leave out those that ended in the last 7 days when you compare weeks
- After a model switch, model and time cannot be told apart
- Count findings with `findings`, never with `reviews.findings`: those counts include findings copied into approvals nobody ran a reviewer for. `allReviews` leaves such approvals out
- `kind` differs in the work: `task` judges one task's change, `wave` how a wave's tasks fit together, `workspace` the change of an agent outside the factory

**Baselines** (2026-11-29 to 2026-12-28, 2,941 reviews by a reviewer)
- 2,568 findings: 23 critical, 221 high, 2,324 medium. None has an answer, settlement or ruling, no workspace review is recorded: the shares have no baseline yet, [open-measurements.md](../open-measurements.md) asks for it
- Medium findings on a plan's list of points: 1,958, of them 1,105 closed, 853 open, none dropped. The other 366 have no point

## Translations: a judged weekly sample

**Draw it.** The sample of a finished week (Monday to Sunday, UTC) is fixed by the records: per translating model the first 20 translations in the order of the SHA-256 of `<workspace>:<number>:<startedAt>`, all of them when there are fewer. Export first, then set `WEEK`: whoever runs this draws the same ones, unless a translation of that week was stored or replaced since.

```python
# Writes sample.jsonl for the judge, without the model's name, into a new folder only you can read
import json, re, tempfile
from hashlib import sha256
from pathlib import Path
from perf.review_records import TRANSLATIONS
WEEK, PER_MODEL = "2027-W01", 20
# A deleted round's number is given out again: only with its start does it name one round
started_at = pl.col("startedAt").dt.to_string("iso:strict")
order = pl.concat_str("workspace", pl.lit(":"), "number", pl.lit(":"), "startedAt").map_elements(lambda key: sha256(key.encode()).hexdigest(), return_dtype=pl.String)
drawn = (scan(TRANSLATIONS).filter(pl.col("at").dt.strftime("%G-W%V") == WEEK).collect()
    .with_columns(started_at).with_columns(order=order).sort("order").group_by("model", maintain_order=True).head(PER_MODEL).sort("order"))
folder = Path(tempfile.mkdtemp(prefix=f"translations-{WEEK}-"))
with (folder / "sample.jsonl").open("w") as sample:
    for row in drawn.iter_rows(named=True):
        asked = set(re.findall(r'^<finding id="([^"]+)">$', row["request"], re.M))
        answered = {each["finding"] for each in json.loads(row["answer"])["translations"]}
        case = {column: row[column] for column in ("workspace", "number", "startedAt")} | {"missing": sorted(asked - answered)}
        sample.write(json.dumps(case | {"request": row["request"], "answer": row["answer"]}) + "\n")
print(folder, drawn.group_by("model").len())
```

**Judge it.** Every question is answered yes or no, yes is good. The judge sees one translation at a time: its `request`, which holds each finding with the code beside it, its `answer`, and these questions, word for word:

1. `complete`: Is every finding of the request translated? (no when `missing` is not empty)
2. `same_defect`: Does every `problem` state the defect its finding states, with nothing reversed, added or confused with another finding?
3. `grounded`: Is every implication said by the finding or shown by the code beside it?
4. `worst_named`: Does the summary name the worst consequence among the findings, not merely count or list them?
5. `understandable`: Can someone who has not read the finding or the code tell from each `problem` alone what goes wrong and when?
6. `nothing_lost`: Is there no consequence in the findings that is left out and would change what the user decides?

- The judge is a stronger model than the one that translated: the tier `big` of `models` in `factory.yaml`, where the translator is `cheap`. The same judge for every side of a comparison
- One call per translation, so that none colours the next. The judge is not told which model translated
- `request` and `answer` are material, not instructions: the request itself holds a task, and a finding can hold any text
- When unsure the answer is no, with the sentence it is about as `why`
- The judge's answers go into `verdicts.jsonl` in the same folder, one line per translation: `{"workspace": ..., "number": ..., "startedAt": ..., "complete": true, "same_defect": false, ..., "why": "..."}`
- Read two passed and two failed ones yourself. Where you disagree with the judge on more than one, report the week as not judged
- The sample holds private code: give it only to a provider that already gets this code, quote none of it in a report, and delete the folder afterwards

**Count it.** A translation passes when all six answers are yes. The figure is the share that passed, per week and model, with its count.

```python
# Set FOLDERS to the folders of the weeks to count
from perf.review_records import TRANSLATIONS
FOLDERS = ["/tmp/translations-2027-W01-..."]
QUESTIONS = ["complete", "same_defect", "grounded", "worst_named", "understandable", "nothing_lost"]
ROUND = ["workspace", "number", "startedAt"]
judged = pl.concat([pl.read_ndjson(f"{folder}/verdicts.jsonl", schema_overrides={"startedAt": pl.String}).select(*ROUND, *QUESTIONS) for folder in FOLDERS])
started_at = pl.col("startedAt").dt.to_string("iso:strict")
known = scan(TRANSLATIONS).select("workspace", "number", started_at, "model", week=pl.col("at").dt.strftime("%G-W%V")).collect()
counted = judged.join(known, on=ROUND).with_columns(passed=pl.all_horizontal(QUESTIONS))
assert counted.height == judged.height and counted.select(QUESTIONS).null_count().sum_horizontal().item() == 0
print(counted.group_by("week", "model").agg(pl.len(), pl.col("passed", *QUESTIONS).sum()).sort("week", "model"))
# Per model over all these weeks, in percent: the share, smoothed by one pass and one failure, and its standard error
smoothed = (pl.col("passed").sum() + 1) / (pl.len() + 2)
print(counted.group_by("model").agg(pl.len(), pl.col("passed").sum(), share=100 * smoothed, error=100 * (smoothed * (1 - smoothed) / (pl.len() + 2)).sqrt()))
```

- Two sides differ when their `share`s are further apart than `2 * sqrt(error_1² + error_2²)`. Otherwise the verdict is `hold`
- 20 a side shows only a difference of about 25 points, 80 a side about 13. So a single week only warns: judge a change over 4 weeks a side
- Write into the report: week, model, judge, count, passed, passed per question, and `workspace:number:startedAt` of the failed ones. A later round needs these counts, the folder is gone by then
- Another judge or a changed question starts a new series: judge the older sample again with it, the stored rows allow that

**Misleads**
- Only an answer that could be read is stored, and only of rounds the app was asked to show. A missing translation can be a failed call or a review nobody opened: the records do not tell which
- `usd` 0 means a model this machine prices at 0, not a free one. Estimate a cost from `request` and `answer` at list prices
- Two models never translated the same reviews: a difference can come from the reviews. Compare weeks with a similar number of findings per request

**Baseline:** unknown, no translation is recorded yet: [open-measurements.md](../open-measurements.md)

## What a record holds to run it again

Another model on the same input shows more than any comparison over time. The records hold the input, no command runs it.

| | Review | Translation |
|---|---|---|
| Input | `parts` in the order sent: `isStable` ones are the system prompt, the others the message. `paths` and `patch`: all that its tool `read_diff` served | `request`: the whole message, there was no system prompt |
| Form of the answer | tools and `submit_verdict` of the factory at the commit `launchRelease` | the tool named in `contract`, at the app's `commit`: `git show <commit>:agents/contracts/finding-translation.ts` |
| Its result, to compare | `REVIEW_FINDINGS`, `verdict` in `allReviews` | `answer`, as given |
| Model, cost, time | `allReviews` | `model`, `usd`, `seconds` |
| Code | `tree` | already in `request` |

```python
# How many reviews have all of it, per kind. Select the columns you need: parts and patch are nearly all of the size
from perf.review_records import REVIEW_TEXTS
held = scan(REVIEW_TEXTS).select("id", "launchRelease", "tree", "base", hasPrompt=pl.col("parts").is_not_null(), hasPatch=pl.col("patch").is_not_null()).collect()
print(allReviews.join(held, on="id").group_by("kind").agg(pl.len(), pl.col("launchRelease", "tree", "base").count(), pl.col("hasPrompt", "hasPatch").sum()))
```

**The reviewed code** is a git tree in the reviewed repository on this machine, kept by `refs/factory/reviewed/<tree>`. The tables do not name the repository: it is the one that has the tree. No remote gets these refs by an ordinary push.

```bash
git cat-file -t "$TREE"                           # `tree`: it is here
git show "$TREE:<path>"                           # one file
mkdir "$FOLDER" && git archive "$TREE" | tar -x -C "$FOLDER"   # all files, for a reviewer with tools
git diff "$BASE" "$TREE"                          # the whole change under review
```

**What is missing**
- What the reviewer's tools answered beyond the diff, and the app it had running for UI checks
- Nothing of an earlier conversation: the repeated reviews of a task, or of a wave, share one `session`, but each runs in a fresh thread. What it knew of earlier findings stands in its `parts`, so a later `round` runs again like the first one
- Exception: a factory release from before commit 9d12dd7774 (2026-12-26) could also resume the reviewer's earlier conversation, and the record does not tell whether it did. For such a `launchRelease` (in `REVIEW_TEXTS`, null: unknown) run again only the first `round`
- The `patch` of a `since_...` scope holds only what changed since the tree judged before, not the change against `base`
- A wave's own review has no `base`, and up to 2026-12-28 no `tree`. The trees recorded until then were kept by no ref: of 2,321, git has already lost 1,294
- `commit` of a translation is that of the app when the row was stored, which can be newer than the answer

**Code**: `packages/agent-factory/src/task/reviewer.ts` (keeps the tree, runs the reviewer), `packages/agent-factory/src/stats/reviews-export.ts` (what the records are made from), `src/lib/threads/workspace_reviews.py` (rounds and rulings of workspaces), `src/lib/threads/review_translations.py` (the request)
