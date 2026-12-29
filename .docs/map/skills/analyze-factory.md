# `skills/analyze-factory`

Skill by which agents analyze the agent factory's cost and run time from its stored records.

A skill is a set of instructions an agent loads when a task calls for it. Its sections each take one topic of the factory's work, such as cost, waiting, rework or reviews, and `frames.py` gives the skill's commands the stored records as polars (table library) frames, using code of `perf/`.

## Boundaries

- What every evaluation shares, such as its terms and the duties of a round, is in `.docs/evaluation.md`, to be read before writing such a skill (AGENTS.md)
- It names commands, interfaces and file paths of the app and the factory by hand, so a change there can require an edit here

## Parent

- [`skills/`](../skills.md)

## Contents

| Name                                                              | Description |
| ----------------------------------------------------------------- | --- |
| [`sections/`](analyze-factory/sections.md)                        | Parts of the analyze-factory skill, one per topic of the factory's work, such as cost, waiting, rework and reviews. |
| [`SKILL.md`](analyze-factory/SKILL.md.md)                         | Skill for analyzing where the agent factory wastes money and time, and for judging its reviews. |
| [`frames.py`](analyze-factory/frames.py.md)                       | Loads the stored factory records as data frames for the analysis commands of the analyze-factory skill. |
| [`open-measurements.md`](analyze-factory/open-measurements.md.md) | Open questions about the agent factory that only later records can answer, each with its baseline and query. |

## Entry points

- [`skills/analyze-factory/SKILL.md`](analyze-factory/SKILL.md.md) — Skill `analyze-factory`, where an analysis of the factory's cost, time or review quality starts

## Imports from

- [`perf/`](../perf.md)
