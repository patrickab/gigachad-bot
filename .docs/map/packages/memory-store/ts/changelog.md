# `packages/memory-store/ts/changelog`

Changelog library: records what landed on a repository's default branch, as a log and as a markdown file.

The agent factory's merge step hands in a title, a text and, for the log, a commit for each landing, meaning a task, a wave (a group of tasks built together) or an interactive session whose work reached the repository's default branch. The library appends them to a log in the repository's memory store, from which the newest landings can be shown as markdown. Separately, it inserts new landings into the text of the changelog file committed in the repository, and the caller writes that file. The file is only added to and never rebuilt from the log, because a fresh clone has the file without the log. A changelog file that does not start with the library's marker line belongs to someone else and is refused.

## Boundaries

- Calls no model and knows nothing of git: the caller supplies texts and commits and writes the changelog file
- The caller cleans model-written texts with the library's cleaning function first: recording and inserting do not

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`index.ts`](changelog/index.ts.md) | Changelog library: records what each merge into a repository changed, as a log and as a markdown file. |

## Entry points

- [`packages/memory-store/ts/changelog/index.ts`](changelog/index.ts.md) — Library import `memory-store/changelog`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)
