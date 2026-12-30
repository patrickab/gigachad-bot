"""The stored factory records as polars frames for the commands of the skill analyze-factory.

- Loads `waves`, `tasks`, `agents`, `reviews` and `gates`, each row with the `tag` and `period` of its wave and with
  `periodMerged`, the merged tasks of that period
- Loads `allReviews`, the reviews a reviewer ran for a task, wave or workspace, and `findings`, each with its `outcome`
- Loads `messages`, those between agents, with the `tag` and `period` of their wave where they have one
- Gives `toolCalls`, one row per tool call of every Pi session with its own `period`, and `toolCallTexts`; lazy, as they are large
- `field` names a value inside nested columns
"""

from datetime import UTC, datetime, timedelta

import polars as pl

from perf.factory_records import AGENTS, GATES, MESSAGES, REVIEWS, TASKS, WAVES, scan
from perf.review_records import WORKSPACE_REVIEWS, finding_outcomes
from perf.tool_calls import TOOL_CALL_TEXTS, TOOL_CALLS

RECENT_FROM = datetime.now(UTC) - timedelta(days=7)
BEFORE_FROM = RECENT_FROM - timedelta(days=28)

pl.Config(
    tbl_rows=-1,
    tbl_cols=-1,
    tbl_width_chars=250,
    fmt_str_lengths=80,
    fmt_table_cell_list_len=-1,
    float_precision=2,
    tbl_formatting="NOTHING",
    tbl_hide_column_data_types=True,
    tbl_hide_dataframe_shape=True,
)


def field(path: str) -> pl.Expr:
    """Read a nested value by its dotted path, for example `figures.input.cacheRead`."""
    column, *names = path.split(".")
    value = pl.col(column)
    for name in names:
        value = value.struct.field(name)
    return value


_started_at = pl.col("startedAt")
_is_recent = _started_at >= RECENT_FROM
_is_before = _started_at.is_between(BEFORE_FROM, RECENT_FROM, closed="left")
_task_counts = scan(TASKS).group_by("wave").agg(startedTasks=pl.len(), mergedTasks=(pl.col("state") == "done").sum())
waves = (
    scan(WAVES)
    .with_columns(period=pl.when(_is_recent).then(pl.lit("recent")).when(_is_before).then(pl.lit("before")))
    .join(_task_counts, on="wave", how="left")
    # A wave cancelled before its first task has no row in the tasks.
    .with_columns(pl.col("startedTasks", "mergedTasks").fill_null(0))
    .with_columns(periodMerged=pl.col("mergedTasks").sum().over("period"))
    .collect()
)

_of_wave = waves.lazy().select("wave", "tag", "period", "periodMerged")
tasks = scan(TASKS).join(_of_wave, on="wave", how="left").collect()
agents = scan(AGENTS).join(_of_wave, on="wave", how="left").collect()
reviews = scan(REVIEWS).join(_of_wave, on="wave", how="left").collect()
messages = scan(MESSAGES).join(_of_wave, on="wave", how="left").collect()

# The runs `factory insights` counts: of waves with run facts, and of a plan outside its waves.
_covered_waves = waves.filter("isCovered")["wave"].implode()
_is_of_plan_alone = pl.col("wave").is_null() & pl.col("plan").is_in(waves["plan"].implode())
gates = scan(GATES).filter(pl.col("wave").is_in(_covered_waves) | _is_of_plan_alone).join(_of_wave, on="wave", how="left").collect()

_kind_of_wave_review = pl.when(pl.col("task").is_null()).then(pl.lit("wave")).otherwise(pl.lit("task"))
allReviews = (
    pl.concat(
        [
            scan(REVIEWS).with_columns(kind=_kind_of_wave_review),
            scan(WORKSPACE_REVIEWS).with_columns(kind=pl.lit("workspace")),
        ],
        how="diagonal",
    )
    # Older approvals carried over without a reviewer lack the scope `unchanged`: only their time shows it.
    .filter(pl.col("wallMs") > 0)
    .select("id", "kind", "at", "wave", "workspace", "round", "scope", "session", "verdict", "model", "thinking", "usage", "wallMs")
    .collect()
)

_answer = pl.col("answer")
_is_settled = pl.col("isSettled").fill_null(False)
_outcome = (
    pl.when(pl.col("mustFix").not_())
    .then(pl.lit("overruled"))
    .when(_answer == "fixed")
    .then(pl.when(_is_settled).then(pl.lit("fixed")).otherwise(pl.lit("fixed, unconfirmed")))
    .when(_answer == "rejected")
    .then(pl.when(_is_settled).then(pl.lit("rejection accepted")).otherwise(pl.lit("rejection not accepted")))
    .when(_answer == "left_open")
    .then(pl.lit("left open"))
)
findings = (
    finding_outcomes()
    .with_columns(outcome=_outcome)
    .join(allReviews.lazy().select("kind", "model", "thinking", review="id"), on="review", how="left")
    .collect()
)

_called_at = pl.col("at")
toolCalls = (
    scan(TOOL_CALLS)
    # The session a copied call was made in has it too.
    .filter(~pl.col("isCopied"))
    .with_columns(
        # The same tool is `map_read` in one engine and `mcp__factory__map_read` in another.
        tool=pl.col("tool").str.replace(r"^mcp__[a-z]+__", ""),
        cost=pl.col("outputCost").fill_null(0) + pl.col("contextCost").fill_null(0),
        period=pl.when(_called_at >= RECENT_FROM).then(pl.lit("recent")).when(_called_at >= BEFORE_FROM).then(pl.lit("before")),
    )
)
toolCallTexts = scan(TOOL_CALL_TEXTS)
