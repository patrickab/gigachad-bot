# `skills/gigachad-plugin/SKILL.md`

Instructions for agents on writing a gigachad plugin: a page with live data for one project.
Entry: Skill `gigachad-plugin`, loaded by the coding role

A plugin adds a page to a project in the sidebar, backed by an optional Python server whose actions both the page and agents call. Coding threads get this skill so that they can build one on request.

Consumes:
- `src/lib/host_programs/plugin_runner.py`, named by a path relative to this folder, to check a plugin

Provides:
- The plugin contract as agents see it: folder layout, `gigachad_plugin` Python API, `gigachad` page API and the sandboxed HTML variant

Invariants:
- It describes the plugin runtime's API by hand: a change to that API must be repeated here

Facts:
- Plugins live in `~/.config/gigachad/plugins/<project>/<plugin>/` unless the backend's `GIGACHAD_PLUGINS_DIR` names another root, never in the project's repository
- The front matter description decides when an agent picks the skill

## Directory

- [`skills/gigachad-plugin/`](../gigachad-plugin.md)
