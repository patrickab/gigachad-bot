# `skills/gigachad-plugin`

Skill that teaches coding agents to write a gigachad plugin: a page with live data for one project.

A plugin adds a page to a project in the app's sidebar, with an optional Python server whose actions both the page and agents can call. Coding threads get this skill (instructions an agent loads when a task calls for them) so that they can build a plugin on request. It describes the plugin interface by hand, so a change to the plugin runtime has to be repeated here. The plugins themselves live in the user's gigachad configuration folder unless the backend's `GIGACHAD_PLUGINS_DIR` names another one, not in a repository.

## Parent

- [`skills/`](../skills.md)

## Contents

| Name                                      | Description |
| ----------------------------------------- | --- |
| [`SKILL.md`](gigachad-plugin/SKILL.md.md) | Instructions for agents on writing a gigachad plugin: a page with live data for one project. |

## Entry points

- [`skills/gigachad-plugin/SKILL.md`](gigachad-plugin/SKILL.md.md) — Skill `gigachad-plugin`, loaded by the coding role
