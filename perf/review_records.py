"""Keeps the agent factory's reviews and the app's translations of them, so that they can be judged and run again.

- Declares `WORKSPACE_REVIEWS`, `REVIEW_FINDINGS`, `REVIEW_TEXTS`, `WORKSPACE_ROUNDS` and `TRANSLATIONS`, which are stored
  and read through `perf.factory_records`
- Provides `finding_outcomes`: what became of every recorded finding
- Never imported by a serving process: polars would cost it memory and start time
"""

import polars as pl

from perf.factory_records import REVIEWS, TIME, Table, scan

COLUMNS_OF_WAVE_REVIEWS_ONLY = ("wave", "task", "round", "scope")
WORKSPACE_REVIEWS = Table(
    name="workspace_reviews",
    schema=pl.Schema(
        {
            "workspace": pl.String,
            **{column: dtype for column, dtype in REVIEWS.schema.items() if column not in COLUMNS_OF_WAVE_REVIEWS_ONLY},
        }
    ),
    key=("id",),
    holds_text=False,
)
# The fields of `ReviewFindingRow` and `ReviewTextRow` in packages/agent-factory/src/answers.ts.
REVIEW_FINDINGS = Table(
    name="review_findings",
    schema=pl.Schema(
        {
            "review": pl.String,
            "finding": pl.String,
            "file": pl.String,
            "line": pl.Int64,
            "severity": pl.String,
            "claim": pl.String,
            "failingScenario": pl.String,
            "fix": pl.String,
            "answers": pl.List(pl.Struct({"round": pl.Int64, "answer": pl.String, "reason": pl.String})),
            "settlements": pl.List(pl.Struct({"round": pl.Int64, "isSettled": pl.Boolean, "reason": pl.String})),
            "ruling": pl.Struct({"mustFix": pl.Boolean, "reason": pl.String}),
            "point": pl.Struct({"state": pl.String, "why": pl.String}),
        }
    ),
    key=("review", "finding"),
    holds_text=True,
)
REVIEW_TEXTS = Table(
    name="review_texts",
    schema=pl.Schema(
        {
            "id": pl.String,
            "launchRelease": pl.String,
            "tree": pl.String,
            "base": pl.String,
            "parts": pl.List(pl.Struct({"name": pl.String, "isStable": pl.Boolean, "text": pl.String})),
            "paths": pl.List(pl.String),
            "patch": pl.String,
            "report": pl.String,
        }
    ),
    key=("id",),
    holds_text=True,
    is_split_by_day=True,  # Hourly exports would otherwise rewrite every prompt and patch ever stored.
)
# A round deleted from the database frees its number for the next one: only with its start does the number name one round.
ROUND_KEY = ("workspace", "number", "startedAt")
# What became of a workspace's findings: the app's database knows it, the factory does not.
WORKSPACE_ROUNDS = Table(
    name="workspace_rounds",
    schema=pl.Schema(
        {
            "workspace": pl.String,
            "number": pl.Int64,
            "startedAt": TIME,
            "verdict": pl.String,
            "failure": pl.String,
            "tree": pl.String,
            "findings": pl.List(pl.String),
            "answers": pl.List(pl.Struct({"finding": pl.String, "answer": pl.String, "reason": pl.String})),
            "settlements": pl.List(pl.Struct({"finding": pl.String, "isSettled": pl.Boolean, "reason": pl.String})),
            "rulings": pl.List(pl.Struct({"finding": pl.String, "mustFix": pl.Boolean, "reason": pl.String})),
        }
    ),
    key=ROUND_KEY,
    holds_text=True,
)
TRANSLATIONS = Table(
    name="translations",
    schema=pl.Schema(
        {
            "workspace": pl.String,
            "number": pl.Int64,
            "startedAt": TIME,
            "tree": pl.String,
            "request": pl.String,
            "contract": pl.String,
            "model": pl.String,
            "answer": pl.String,
            "usd": pl.Float64,
            "seconds": pl.Float64,
            "commit": pl.String,
        }
    ),
    key=ROUND_KEY,
    holds_text=True,
)


def finding_outcomes() -> pl.LazyFrame:
    """Tell for each row of `REVIEW_FINDINGS` what was last said of it; what nobody said is null.

    - `workspace`: null for a finding of a wave's review
    - `answer`, `answerReason`: of who had to fix it
    - `isSettled`: whether the last reviewer asked about it closed it
    - `mustFix`: the ruling of the wave's orchestrator or of the workspace's user
    - `pointState`: of a medium finding on its plan's list of points
    """
    workspace_of_review = scan(WORKSPACE_REVIEWS).select("workspace", review="id")
    last_answer = pl.col("answers").list.last().struct
    last_settlement = pl.col("settlements").list.last().struct
    outcomes = (
        scan(REVIEW_FINDINGS)
        .join(workspace_of_review, on="review", how="left")
        .select(
            "review",
            "finding",
            "at",
            "severity",
            "workspace",
            answer=last_answer.field("answer"),
            answerReason=last_answer.field("reason"),
            isSettled=last_settlement.field("isSettled"),
            mustFix=pl.col("ruling").struct.field("mustFix"),
            pointState=pl.col("point").struct.field("state"),
        )
    )

    # The factory leaves these null for a workspace's finding, so at most one side of each pair has a value.
    workspace_answers = _last_said_in_rounds("answers").rename({"reason": "answerReason"})
    workspace_settlements = _last_said_in_rounds("settlements").drop("reason")
    workspace_rulings = _last_said_in_rounds("rulings").drop("reason")
    for said in (workspace_answers, workspace_settlements, workspace_rulings):
        outcomes = outcomes.join(said, on=("workspace", "finding"), how="left", suffix="InRounds")
    return outcomes.with_columns(
        pl.coalesce(column, f"{column}InRounds") for column in ("answer", "answerReason", "isSettled", "mustFix")
    ).select(pl.exclude("^.*InRounds$"))


def _last_said_in_rounds(column: str) -> pl.LazyFrame:
    """Return the newest entry of the list `column` of `WORKSPACE_ROUNDS` per workspace and finding."""
    entries = scan(WORKSPACE_ROUNDS).sort("startedAt").select("workspace", column).explode(column)
    entry_fields = pl.col(column).struct.unnest()
    said = entries.filter(pl.col(column).is_not_null()).select("workspace", entry_fields)
    return said.group_by("workspace", "finding", maintain_order=True).last()
