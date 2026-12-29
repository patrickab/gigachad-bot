# `skills`

Skills shipped in this repository: instructions agents load when a task calls for them.

They hold guidance needed only for some tasks, so that it need not fill every thread's prompt. One covers building a gigachad plugin (a page with live data for one project), one how the user wants LaTeX written, and two how to analyze this app's performance and the agent factory's cost and run time. Which threads get a skill is named outside this folder, by a role (a kind of agent thread) in `roles/` or for threads working in this repository by `.agents/place.md`; the LaTeX chat's role also loads the LaTeX guide in full. The skills name commands, interfaces and file paths of the app and the factory by hand, so a change there can require an edit here.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`analyze-factory/`](skills/analyze-factory.md)         | Skill by which agents analyze the agent factory's cost and run time from its stored records. |
| [`analyze-performance/`](skills/analyze-performance.md) | Skill by which agents analyze where the app's time goes and how it performs. |
| [`gigachad-latex/`](skills/gigachad-latex.md)           | Skill that tells agents how the user wants LaTeX written. |
| [`gigachad-plugin/`](skills/gigachad-plugin.md)         | Skill that teaches coding agents to write a gigachad plugin: a page with live data for one project. |

## Imports from

- [`perf/`](perf.md)
