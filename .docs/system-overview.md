Generated from 27160813 on 2026-12-23 with /repomix.

# System overview

GigaChad Bot is a self-hosted workspace for model chats, coding agents, documents, notebooks and visual thinking. Models may be cloud or local; histories and files stay on your own machine.

How it is built and what must hold: [architecture](architecture.md). Which file owns what: [module map](module-map.md). Runbooks: [documentation index](../AGENTS.md#documentation).

## Concepts

| Concept | Meaning |
| --- | --- |
| Chat | A conversation with a model, with branches, attachments and optional tools |
| Thread | A conversation with a coding agent: a Pi session that works in a folder and keeps running without a browser |
| Role | What a thread starts with: model, tools, extensions, prompt. `coding` for the Pi tab, `supervisor` for driving the factory, `workbench-<kind>` for file chats |
| Workspace | A thread's own git worktree and branch, with a live preview, until it is merged or released |
| Project | Chats, documents, canvases, an architecture model and a small task board, optionally linked to a mounted code folder |
| Mount | A folder of the backend's machine made available for browsing, editing and git review |
| Document | A file the app owns, or a reference to a mounted file. Editing a reference edits the original |
| Canvas | An infinite drawing surface with ink, notes, pages, images and document windows |
| Architecture workspace | A project's LikeC4 model, edited as diagrams or as `.c4` source |
| Workbench | One file or LaTeX project as Neovim, rendered view and agent chat side by side |
| Factory task, wave | A task is a coding run the factory drives through checks, review and merge. A wave is a set of tasks merged as a whole |
| Decision | A question an agent asks you, or a choice it made for you that you can overrule |
| Memory | Durable facts about you in a topic tree that coding threads read and extend |
| Share link | A secret address that gives its holder one stored resource |
| Host access | The permission to run code on the machine. Threads, factory, workbench, notebooks, Neovim and the shell need it |

## Running it

- Needs Linux with Bash, Python 3.12 or 3.13, `uv`, and Docker with Compose. `./run.sh` installs the rest and starts everything; the first run is large because of the local PDF parser.
- Missing database credentials: setup asks before it creates a database. For an existing one, restore its password instead.
- Provider logins and keys come from Pi. Other secrets go into `~/.secrets`, options into `~/.config/gigachad-bot/env`.
- Without Pi, chats have no models either: every model call goes through genai-host.
- Production is a separate setup: [deployment](deployment.md).

| Client | For |
| --- | --- |
| `/` | The full workspace |
| `/m` | The phone: sessions, threads, chats, canvases, files, workbench |
| Desktop app | The workspace in its own Linux window: [desktop](desktop.md) |

## Chats and projects

- Pick a model of any provider Pi is logged in to, or a local Ollama model. The last one used becomes the default.
- Branch from any message and merge a branch back. Editing a question removes the later turns and asks again.
- Attach uploads, mounted files, documents, drawings and diagrams, and switch attachments off without deleting them.
- Tools are enabled per chat: web search, deep research, diagrams, mind maps, plots and a sandboxed workspace agent. An unavailable service says so and is never replaced silently.
- Renaming a project or file updates every reference, and open tabs follow on all devices. A name in use is refused.
- Deleting something also deletes what was derived from it, once nothing else uses it. There is a short undo; mounted files are never deleted.
- Dictate into a composer: the host transcribes the recording.

### What an attachment sends later

| Attachment | Later messages use |
| --- | --- |
| Mounted file or document | Its current text |
| Missing file | Its last known text, read-only |
| Referenced PDF | Its extracted text; right after a change possibly still the old one |
| Pasted image, drawing, canvas or diagram | The snapshot; attach again for changes |

## Coding threads

1. Open a Pi tab, or choose a folder in an empty chat, and write the task.
2. In a repository the factory knows, the thread gets its own workspace: a branch and worktree nobody else edits, started from the branch picked in the composer.
3. Watch the run: tool calls, subagents, the agent's browser, its factory waves.
4. Look at the diff and the live preview, which reloads as the agent edits.
5. Say "review and merge" or click **Review, fix & merge**: findings are fixed and reviewed again, at most three reviews, and an approved change merges by itself. **Merge now** skips review and tests.
6. Keep writing in the same thread after the merge: it goes on in a fresh workspace.

- While the agent runs you can steer it, hold a follow-up until the turn ends, or interrupt.
- Fork a thread at any turn, or edit a turn to rewind there. Rewinding restores the files.
- `/` lists the session's commands and your own skills (`/skill:<name>`). A skill costs no context until you call it.
- `/btw` asks a side question without touching the thread. `!` runs a shell command and shows the agent its output, `!!` keeps it to yourself.
- An agent that needs a secret asks for it. You answer with a password-manager reference or a value, and the agent never sees it.
- Take over the agent's browser from the Browser panel when it is stuck, for example at a login.
- Pi sessions started in a terminal appear as threads on their own.
- Runs continue without an open tab and across restarts of the app.

## Agent factory

The factory (`packages/agent-factory`) runs tasks without you: a coder and the repository's checks, in rounds, until one passes and is merged. A single task lands on the checks alone. A reviewer judges a wave as a whole before it lands, and one of its tasks on its own only on request. GigaChad shows and steers it. Details: [agent factory](agent-factory.md).

1. Open a repository's factory board. Without a `factory.yaml` it offers a draft to save.
2. Create a task, or let a supervisor thread brainstorm, plan and start a wave.
3. Follow the board: working, merging, finished, and what waits for you.
4. Comment on lines of the diff to start another round, or approve, answer, retry, cancel.
5. Start a preview of the task's code when the repository defines one.

- Decisions of all agents arrive in one inbox. "Decided for you" lists what they chose on your behalf, with the option to overrule.
- The factory panel beside a thread shows its waves, plan, documents and analytics.
- Deleting a merged task reverts its commit. A conflicting revert refuses the delete.
- The checks and review rules come from the target branch, so a coder cannot change them for its own task.

## Files and documents

- Mount a folder to browse and edit it in place, or paste a git link to clone and mount it.
- Text, PDFs, images, notebooks, canvases and diagrams open in a fitting view. All views follow changes on disk live.
- PDFs can be annotated. Annotations belong to the content: copies share them, a changed file starts fresh.
- Ask about a PDF or a selected passage in a side chat.
- An uploaded PDF is converted to Markdown in the background. Two PDFs with the same name replace each other in the library.
- Notebooks run on a kernel of a nearby `.venv` or the app's own Python.
- Review a repository's changes as a diff and leave notes for an agent. Notes stay with their code when lines move.
- Create, switch and remove worktrees per mount. The main checkout is never switched.

## Workbench

- Markdown and LaTeX files open as Neovim, rendered view and agent chat. Without host access or Neovim they open in the regular editor.
- A project document moves to disk the first time, so the agent can edit it. Mounted files stay where they are.
- Edits by an agent or another device merge into your unsaved text. On the same lines the incoming text wins without notice: save before an agent edits lines you are changing.
- LaTeX rebuilds on every change and keeps the last good PDF when a build fails. Double-click the PDF to jump to the source.
- A LaTeX project is a folder with one root document, and it has one chat.
- Presentations start from a template set. Add slides from its primitives, then present with a presenter and an audience window.

## Canvas and architecture

- Draw, write, and place pages, images, PDFs, documents and diagrams on a canvas. Saved canvases synchronize live between devices.
- Capture a region for a chat, or export page frames as a PDF. Exports leave out the contents of live windows.
- Share a canvas by link: holders edit it with you until you revoke it.
- Edit a project's architecture in the diagram or in its `.c4` sources. Invalid edits are refused with file and line.
- Removing an element from a view keeps it in the model; deleting it from the model removes it everywhere.

## Memory

- Coding threads get a topic tree of facts about you in their prompt and read or save facts with tools. Chats and the other roles have no memory.
- Browse and correct it in the memory window.
- Memory belongs to the machine's owner: logins without host access have none.

## Limits worth knowing

- A reference is not a backup: when the file is gone, only its last text remains.
- Unsaved text in Neovim is lost when the tab closes or the connection drops.
- Mounting a folder makes everything in it readable, secrets included.
- Services fail independently and visibly: no failure is shown as an empty success.
