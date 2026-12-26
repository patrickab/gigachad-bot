---
name: gigachad-plugin
description: Create or change a gigachad plugin, a page inside gigachad for one project (tables, plots, dashboards, small tools) with live data from the project's files or code. Use when the user asks for a plugin, or for a browsable overview, dashboard or database view of a project in gigachad.
---

# gigachad plugins

A plugin is a folder that adds a page to one project in gigachad's sidebar. Its page and you, the agent, use the same actions, so a change you make shows on the user's open page at once.

```text
~/.config/gigachad/plugins/<project>/<plugin>/
  plugin.json   required: {"title": "Experiments", "description": "one line, also shown to agents"}
  page.tsx      a React page, or page.html for a sandboxed standalone one
  server.py     optional: the actions
  data/         the plugin's own saved state, created for you
```

- `<project>`: the project's slug, its name in the sidebar in lower case with hyphens for spaces (`PDE frog` is `pde-frog`, `pde_frog` stays). Usually the repository folder's name. Ask when unsure
- `<plugin>`: lower case letters, digits, `-` and `_`
- Never put it into the project's repository

## Steps

1. Look at the project's real files first: formats, missing and stale values, how many there are
2. Write `plugin.json`, `server.py`, `page.tsx`
3. Check it with the project's Python. `<runner>` is `../../src/lib/host_programs/plugin_runner.py` from this skill's folder:
   ```bash
   <project folder>/.venv/bin/python <runner> <plugin folder> --project <project folder>              # loads server.py, compiles page.tsx, lists the actions
   <project folder>/.venv/bin/python <runner> <plugin folder> --project <project folder> --call runs '{"dataset": "cooldata"}'
   ```
   Without a `.venv` in the project, use `python3`. Look at the returned rows: are they right and complete?
4. Tell the user to open it: project, Plugins, title. It appears within 10 seconds, and an open page reloads when you save a file
5. From the project's next message on you have `plugin_list` and `plugin_call`, which run its actions

## server.py

Runs in its own process, with the project's folder as working directory and its `.venv`, so it can import the project's code.

```python
import json
from gigachad_plugin import action, changed, data, project   # data, project: pathlib.Path

@action(watch="experiments/**/state.json")
def runs(dataset: str | None = None) -> list[dict]:
    """The runs, newest first."""
    return [json.loads(path.read_text()) | {"run": path.parent.name}
            for path in sorted(project.glob("experiments/**/state.json"), reverse=True)]

@action
def add_note(run: str, text: str) -> None:
    """Save a note on a run."""
    notes = data / "notes.json"
    saved = json.loads(notes.read_text()) if notes.exists() else {}
    notes.write_text(json.dumps(saved | {run: text}))
    changed()
```

- Pages read their shown actions again when a file matching `watch` changes (one glob or a list, relative to the project, or absolute for files outside it) or the server calls `changed()`
  - Start a glob with a fixed folder: `**/state.json` watches the whole project with its `.venv`
  - Call `changed()` in every action that saves something. A background thread may call it too, to stream progress
- Results are JSON: dataclasses, paths, dates and numpy values are converted, NaN becomes null. No DataFrames: `df.to_dict("records")`
- Type hints and the docstring are all another agent sees of an action. Write them for it
- Actions run in parallel threads. Guard shared state with a lock
- A raised exception reaches the page and the agent as its message. Skip a single broken file instead of failing the whole list, and say so in its row
- The process starts on demand and stops 10 minutes after the last page closed and the last call ended. Anything to keep belongs in `data/`

## page.tsx

```tsx
import { useState } from "react"
import { useAction, callAction, Table, Markdown, fileUrl } from "gigachad"

export default function Page() {
  const { data, error, loading, reload } = useAction("runs", { dataset: "cooldata" })
  const [run, setRun] = useState<any>(null)
  if (error) return <pre>{error}</pre>
  if (!data) return null
  return <>
    <Markdown content={"## Runs with $\\nu < 10^{-3}$"} />
    <Table rows={data} columns={["run", { key: "loss", label: "Loss" }]} sort="-loss" filter onRowClick={setRun} />
    {run && <img src={fileUrl(run.plot)} alt="Loss curve" style={{ maxWidth: "100%" }} />}
  </>
}
```

| From `gigachad` | What it is |
|---|---|
| `useAction(name, input?)` | An action's result, kept current: `{data, error, loading, reload}` |
| `callAction(name, input?)` | Runs an action once, for buttons. Rejects with the action's error |
| `<Table rows columns? sort? filter? onRowClick?>` | Sortable table. A column is a key or `{key, label?, render?(value, row)}` |
| `<Markdown content>` | gigachad's Markdown with LaTeX, code and diagrams |
| `fileUrl(path)` | URL of a file by its absolute path, for images. The file must lie in a folder mounted in gigachad |

- Imports: `react`, `gigachad` and files beside the page. No packages
- Style with inline `style` and the app's variables, so it follows the theme: `var(--ink)`, `--ink-muted`, `--ink-subtle`, `--ink-faint`, `--paper`, `--surface`, `--surface-elevated`, `--divider`. Tailwind classes are not reliable here
- The app is monochrome. Use colour only where it carries meaning in the data
- The page runs inside the app: an endless loop freezes the user's tab

## page.html

A standalone document in a sandbox, for an existing HTML page or a library loaded from an https URL. It cannot use `fetch` or show project files.

```js
const runs = await gigachad.call("runs", { dataset: "cooldata" })
gigachad.onChange(async () => render(await gigachad.call("runs")))
```
