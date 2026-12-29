# Messages between agents

One row of `messages` per message of the factory's pools, without its text. Messages between chats (gigachad's intercom) are not in it.

- `outcome` null: not received when it was last exported. `returned`: the recipient had ended and the sender was told. `dropped`: both had ended
- Only an orchestrator whose wave is queued, blocked or in review, the planner, and a coder at rest may rightly let a message wait: judge `settleMs` per role
- A question with a default holds nobody up when it stays unanswered

```python
# Lost or stuck: the first two columns should stay near 0.
is_stuck = pl.col("outcome").is_null() & (pl.col("sentAt") < datetime.now(UTC) - timedelta(hours=1))
print(messages.filter(pl.col("sentAt") >= RECENT_FROM).group_by("fromRole", "toRole").agg(
    stuck=is_stuck.sum(),
    dropped=(pl.col("outcome") == "dropped").sum(),
    returned=(pl.col("outcome") == "returned").sum(),
    messages=pl.len(),
    medianSettleS=pl.col("settleMs").median() / 1000,
    slowestSettleS=pl.col("settleMs").max() / 1000,
).sort("stuck", "dropped", "messages", descending=True))

# Questions: how many got an answer, and how long it took.
print(messages.filter(pl.col("kind") == "question", pl.col("sentAt") >= RECENT_FROM).group_by("fromRole", "toRole").agg(
    questions=pl.len(),
    unanswered=pl.col("answeredAt").is_null().sum(),
    medianAnswerMin=pl.col("answerMs").median() / 60_000,
))
```

Tasks whose coder exchanged direct messages with another coder or a reviewer, against the others. A difference is no proof of a cause: harder tasks also talk more.

```python
direct = messages.filter(pl.col("pool") == "wave", pl.col("kind") != "returned")
talking = pl.concat([direct["fromTask"], direct["toTask"]]).drop_nulls().unique().implode()
rejected = reviews.filter(pl.col("verdict") == "rejected").group_by("task").agg(rejections=pl.len())
print(tasks.filter(pl.col("period") == "recent", pl.col("role") == "coder").join(rejected, on="task", how="left").group_by(
    hasDirectMessages=pl.col("task").is_in(talking), isConflictTask=pl.col("key").str.starts_with("conflict-")
).agg(
    tasks=pl.len(),
    meanRounds=pl.col("roundCount").mean(),
    meanRejections=pl.col("rejections").fill_null(0).mean(),
    meanCost=pl.col("cost").mean(),
))
```
