# `skills/analyze-performance`

Skill by which agents analyze where the app's time goes and how it performs.

A skill is a set of instructions an agent loads when a task calls for it. Its sections each take one area of the app, such as the backend, search or session start, and measurements still open are kept beside them.

## Boundaries

- What every evaluation shares, such as its terms and the duties of a round, is in `.docs/evaluation.md`, to be read before writing such a skill (AGENTS.md)
- It names commands, interfaces and file paths of the app by hand, so a change there can require an edit here

## Parent

- [`skills/`](../skills.md)

## Contents

| Name                                                                  | Description |
| --------------------------------------------------------------------- | --- |
| [`sections/`](analyze-performance/sections.md)                        | Parts of the analyze-performance skill, one per area examined, such as the backend, search and session start. |
| [`SKILL.md`](analyze-performance/SKILL.md.md)                         | Skill for measuring gigachad's speed and data use and finding what makes it slow or stuttering. |
| [`open-measurements.md`](analyze-performance/open-measurements.md.md) | Open performance questions that only later records can answer, each with its baseline and way of counting. |

## Entry points

- [`skills/analyze-performance/SKILL.md`](analyze-performance/SKILL.md.md) — Skill `analyze-performance`, where an analysis of the app's speed starts
