"""The stored factory records as polars frames for the commands of the skill analyze-factory.

Loads `waves`, `tasks`, `agents`, `reviews` and `gates`, each row with the `tag` and `period` of its wave and with
`periodMerged`, the merged tasks of that period. `field` names a value inside nested columns.
"""

from datetime import UTC, datetime, timedelta

import polars as pl

from perf.factory_records import AGENTS, GATES, REVIEWS, TASKS, WAVES, scan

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

# The runs `factory insights` counts: of waves with run facts, and of a plan outside its waves.
_covered_waves = waves.filter("isCovered")["wave"].implode()
_is_of_plan_alone = pl.col("wave").is_null() & pl.col("plan").is_in(waves["plan"].implode())
gates = scan(GATES).filter(pl.col("wave").is_in(_covered_waves) | _is_of_plan_alone).join(_of_wave, on="wave", how="left").collect()
