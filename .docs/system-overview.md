Refreshed from fac155f2 on 2026-12-24 with /repomix.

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
| Reading | How a thread with a workspace runs during and after its merge: in the repository's main checkout, which it cannot change |
| Scheduled task | A prompt sent to a coding agent at set times, in a new thread per run or always in the same one |
| Project | Chats, documents, canvases, an architecture model and a small task board, optionally linked to a mounted code folder |
| Mount | A folder of the backend's machine made available for browsing, editing and git review |
| Document | A file the app owns, or a reference to a mounted file. Editing a reference edits the original |
| Canvas | An infinite drawing surface with ink, notes, pages, images and document windows |
| Architecture workspace | A project's LikeC4 model, edited as diagrams or as `.c4` source |
| Workbench | One file with its agent chat. Markdown: the page to edit on the right of the chat. LaTeX file or project, notebook: the PDF or cells, or the editor, in the center, the chat on the right |
| Factory task, wave | A task is a coding run the factory drives through checks and merge. A wave is a set of tasks reviewed and merged as a whole |
| Decision | A question an agent asks you, or a choice it made for you that you can overrule |
| Memory | Durable facts about you in a topic tree that coding threads read and extend |
| Zettelkasten | Markdown notes in folders, which agents write on your word, for you to read up on topics later |
| Share link | A secret address that gives its holder one stored resource |
| Plugin | A page with actions of its own for one project, used by you and by the project's agents |
| Host access | The permission to run code on the machine. Threads, factory, plugins, workbench, notebooks, Neovim and the shell need it |

## Running it

- Needs Linux with Bash, Python 3.12 or 3.13, `uv`, `bun`, Pi, `bubblewrap`, and Docker with Compose. `./run.sh` installs the packages and starts everything. The local PDF parser downloads its models, about 2 GB.
- Missing database credentials: setup asks before it creates a database. For an existing one, restore its password instead.
- Provider logins and keys come from Pi. Other secrets go into `~/.secrets`, options into `~/.config/gigachad-bot/env`.
- Without Pi, chats have no models either: every chat model is reached through genai-host.
- Production is a separate setup: [deployment](deployment.md).

| Client | For |
| --- | --- |
| `/` | The full workspace |
| `/m` | The phone: start and follow agents, chats and factory tasks, review and land changes, answer open questions, browse and edit files, LaTeX and Markdown with their agent, canvases read-only |
| Desktop app | The workspace in its own window on Linux and Windows, the phone UI as an Android app: [desktop](desktop.md) |

## Chats and projects

- Pick a model of any provider Pi is logged in to, or a local Ollama model. The last one used becomes the default.
- Branch from any message and merge a branch back. Editing a question removes the later turns and asks again.
- Attach uploads, mounted files, documents, drawings and diagrams, and switch attachments off without deleting them.
- Tools are enabled per chat: web search, reading web pages and interactive plots, the same tools agents have. A chat on the phone uses the tools last chosen on the desktop. A reply may use several of them. An unavailable service says so.
- Diagrams and mind maps need no tool: the model writes them into its reply. `$latex-ocr` with an attached image extracts its text and LaTeX.
- Renaming a project or file updates every reference. Open tabs follow a file rename in every window and on all devices, a project rename only in the window that made it. A name in use is refused.
- Deleting something also deletes what was derived from it, once nothing else uses it. There is a short undo. Mounted files and text extracted from PDFs are never deleted.
- Dictate into a composer: the host transcribes the recording.

### What an attachment sends later

| Attachment | Later messages use |
| --- | --- |
| Mounted file or document | Its current text |
| Missing file | Its last known text, read-only |
| Referenced PDF | Its extracted text; right after a change possibly still the old one |
| Pasted image, drawing or canvas picture | Nothing: it goes only with its own message, unless you switch it on again |
| Architecture | The snapshot as text; attach again for changes |

## Coding threads

1. Open a Pi tab, or choose a folder in an empty chat, and write the task.
2. In a repository the factory knows, the thread gets its own workspace: a branch and worktree started from the branch picked in the composer. New commits of that branch are merged into it while you work.
3. Watch the run: tool calls, its subagents and factory agents (one list: state and model or tier of each, a subagent's report, ended ones too; behind a count in the top bar while some work, and always behind the cost at the composer), the agent's browser, its factory waves.
4. Look at the diff (key `d`: the branch's changes, or the uncommitted ones of the checkout when the session has no open worktree) and the live preview (eye icon in the composer row, or key `p`). The preview opens in the side panel and reloads as the agent edits. The factory icon beside the eye opens the session's own plans, in a session that has factory work.
5. Say "review and merge" (or "rfm"): findings are fixed and reviewed again, at most three reviews, and an approved change merges by itself. An objection before that stops the merge. The branch icon in the composer row fills like a clock while it merges and shows each review, its fixes and the merge as steps; a failed merge is tried again there. "Merge now" skips review and tests. Either merge waits while the thread, a fork or a side question still works in the worktree, names the sessions it waits for, and then starts by itself.
6. Keep writing in the same thread while it merges and after: the agent answers questions from the main checkout, which it can read but not change, and the merge does not wait for it. Until the merge is through, that checkout does not hold it yet. The composer row, also on the phone, says "Read-only" while the thread only reads.
7. Ask for the next change in the same thread: the agent requests a worktree by itself, ends its turn and goes on there with the task. After a merge that is a fresh workspace, after a merge that failed for good the one still open. When none can be opened, the thread tells you.

- Press the session in front again to show its factory view on its own plans, and once more for the chat alone. Only a session that started waves or plans has one.
- While the agent runs you can steer it, queue a follow-up for after the turn, or interrupt. The engine holds both until the agent reads them, so you can still edit or remove them, and several steers reach the agent as one message.
- Go back to any turn of a thread, which removes every later one, or edit a turn to replace it and what follows. The files keep their changes.
- `/` lists the session's commands, `$` your own skills (`$<name>`, at the start of a message). A skill costs no context until you call it.
- `/btw` asks a side question without touching the thread. `!` runs a shell command and shows the agent its output, `!!` keeps it to yourself.
- Select a passage of an answer to comment on it or ask about it. Comments stay highlighted, collect above the composer and go out with your next message. A question is answered at the passage, outside the thread. Plain chats take comments only.
- An agent that needs a secret asks for it. You answer with a password-manager reference or a value, and the agent never sees it.
- Take over the agent's browser from the Browser panel when it is stuck, for example at a login.
- Pi sessions started in a terminal appear as threads on their own.
- The inbox lists what needs you first (a question, a failed run or merge), then what is done and unread, however old, then what works. Recent holds every other session for 8 hours after its last activity or after you last read it on any device, until you archive it. The order of the inbox holds still while the pointer or keyboard is in it. The phone's list also puts first what needs you, then what works, merges and waves included.
- A system notification comes for what needs you and for finished work, also after a merge. It stays away for the session in view, a run you stopped in this app, and a session whose subagents, waves or merge still go on. Several at once come as one; while you type a message, finished work waits up to three minutes.
- Runs continue without an open tab and across restarts of the app.
- Click the repository's name in a session's composer to explore it. The left sidebar lists its files (Map), the pages of `.docs` (Docs) or what an agent loads of the map with token counts (Agents); the middle shows the graph or the picked text, the side panel what the map tells of a file or directory. Escape goes back one step at a time.
- Point at the preview: the button in its bar lets you click an element, which goes into the composer as a chip. The agent gets its selector, text, component names and place, you write what should change. Not on the phone.
- A thread stopped by a used-up usage limit goes on by itself once there is quota again, by a reset or another account. It says so above the composer. A message of yours or archiving it ends the wait.
- Ask for parallel work and the agent starts child sessions, at most four at a time: ordinary threads with their own worktree that you can open and steer. It is woken with their results and merges their branches into its own. That needs a repository that gives sessions worktrees.

## Scheduled tasks

A prompt that runs without you, once or again and again: a nightly test run, a weekly dependency check, a reminder to a thread.

- **Create**: open Scheduled tasks in the sidebar's settings menu, or tell a coding thread "run the tests every weekday at 8". Agents schedule only when you ask, and see all your tasks.
- **When**: once, at an interval, daily, on weekdays, weekly, biweekly (from the next chosen weekday on), monthly or as a cron expression. Runs of a task are at least 5 minutes apart.
- **Where**: a new thread in a folder for each run, which gets its own workspace in a repository the factory knows, or one existing thread, which remembers the earlier runs.
- **Manage**: the window shows the next run and the last ones. Pause, edit, delete or run a task now, and open a run's thread from it.
- **Missed runs**: when the machine was off or the last run took too long, one late run replaces all that were missed.
- A thread at work gets the prompt after its turn. A task whose thread was archived or deleted pauses itself.
- Development and production keep their own tasks. A preview starts none by itself, only with "Run now".
- The phone app does not show them yet.

## Agent factory

The factory (`packages/agent-factory`) runs tasks without you: a coder and the repository's checks, in rounds, until one passes and is merged. A single task lands on the checks alone. A reviewer judges a wave as a whole before it lands, and one of its tasks on its own only on request. GigaChad shows and steers it. Details: [agent factory](agent-factory.md).

1. Open a repository's factory board. Without a `factory.yaml` it offers a draft to save.
2. Create a task, or let a supervisor thread brainstorm, plan and start a wave.
3. Follow the board: working, merging, finished, and what waits for you.
4. Comment on lines of the diff to start another round, or answer its question, retry, cancel or delete it.
5. Start a preview of the task's code when the repository defines one.

- The factory opens from the sidebar as a tree of plans, each with its goals, their tasks and agents, and how far they are: what waits for you, what is being built and why it is stuck, what comes next, and what landed since you last looked. The graph beside it shows the same plans.
- A click opens a plan, goal or task at the right: what must hold, its tasks, and for a landed plan what changed. Agents, cost and run time stand there under More.
- "Waits for you" holds open questions of a plan and plans to approve. "Decided for you" lists what they chose on your behalf, with the option to overrule.
- Findings open from the sidebar as well: how many of which weight, a map by category and a card each. A click opens one at the right, explained and with the recommended solution first.
- Deleting a merged task reverts its commit. A revert that conflicts, also with uncommitted changes, or whose target branch is not checked out refuses the delete.
- The checks and review rules come from the target branch, so a coder cannot change them for its own task.

## Files and documents

- Mount a folder to browse and edit it in place, or paste a git link to clone and mount it.
- Text, PDFs, images, notebooks, canvases and diagrams open in a fitting view. All views follow changes on disk live.
- PDFs can be annotated. Annotations belong to the content: copies share them, a changed file starts fresh.
- Ask about a PDF in a side chat.
- Select text in a PDF or a workbench document to ask about it or comment on it. Comments collect in a bar below the document, survive a reload and go to its chat together. One whose text changed meanwhile is kept and marked.
- A PDF attached from a mount or added to a project is converted to Markdown in the background, one uploaded into a chat when you send. Two PDFs with the same name replace each other in the library.
- Notebooks run on a kernel of a nearby `.venv` or the app's own Python.
- Review a repository's changes as a diff and leave notes for an agent. Notes stay with their code when lines move.
- Create, switch and remove worktrees per mount. The main checkout is never switched, but a new worktree first updates its base branch.

## Workbench

- A Markdown file opens as its chat with the file as one tab of the right panel, edited there without a terminal. That needs host access; otherwise it opens in the regular editor.
  - A click on the page opens that block for editing. Its formulas stay drawn except the one the cursor is in. A button shows the source instead, for headers, tables and broken syntax
  - Both save by themselves, merged with what an agent wrote meanwhile. On the same lines the agent's text wins, and a message offers yours to copy. It stays until you copy the text or close it, also when the file is closed
- A LaTeX file opens as Neovim, built PDF and agent chat. That also needs Neovim and the "Neovim editor" setting, which is off by default. Changing the setting stores the unsaved text of every open document before its editor is replaced; a document that cannot be stored keeps its editor.
- It opens on the PDF with the chat in the right sidebar. The center shows PDF or editor, never both; switch in the top bar or with the keys in `ui.md`.
- Any file's chat can go on with a session that began elsewhere: its session menu lists the file's own sessions, then others, those of the same repository first. The session keeps its history, role and folder, and its next message names the document.
- Escape saves and closes the file.
- A notebook opens the same way, its cells in place of the PDF. Named by its path in a chat it opens as a tab in the right sidebar beside that chat.
- A project document moves to disk the first time, so the agent can edit it. Mounted files stay where they are.
- Edits by an agent or another device merge into your unsaved text in Neovim. On the same lines the incoming text wins without notice: save before an agent edits lines you are changing.
- A file deleted or moved outside the app does not come back by itself: the save is refused with a message. Saving by hand twice writes the file anew; closing or switching never does. A Markdown workbench and a notebook never write it anew and offer your unsaved text to copy when they close.
- A save in the phone's text editor merges with what an agent wrote meanwhile. On the same lines it is refused with a message.
- LaTeX rebuilds on every change and keeps the last good PDF when a build fails. Double-click the PDF to open the editor at that place.
- A LaTeX project is a folder. Each root document in it builds on its own, and all its files share their chats.
- Presentations start from a template set. Add slides from its primitives, then present with a presenter and an audience window.

## Canvas and architecture

- Draw, write, and place pages, images, PDFs, documents and diagrams on a canvas. Saved canvases synchronize live between devices.
- A canvas opens large in the center. The grip on its top edge, dragged to the left or tapped, puts it into the left sidebar beside the chat, where it hides the projects and stays while you switch tabs. The same grip makes it large again.
- C4 diagrams, documents, PDFs, images, plots, rendered Markdown and plugins float through the pop-out button where they show. A window dragged onto the top bar gets its own tab, at the right edge a tab in the side panel, and at the left edge it goes into the sidebar.
- Closing a view only closes the window. A document's unsaved text is stored before it closes or moves between tab and window; when that fails, it stays. Closing or moving a canvas also stores the text being edited in its windows.
- Opening a file or chat over an unsaved document stores its text first. When that fails, the document stays and the new item opens in a tab of its own.
- A Markdown workbench's document floats and snaps too. Its chat then fills the tab, with the document's earlier sessions in the top bar. LaTeX documents and notebooks stay in their tab.
- Any agent chat can write a document. Opened from there it gets a tab of its own; snapped in beside a chat it belongs to that chat: comments go there, and the chat joins the document's sessions. Just opening it attaches nothing, the first message sent beside it does
- Capture a region for a chat. Captures show PDF pages but leave out the contents of other live windows.
- Share a canvas by link: holders edit it with you until you revoke it.
- Edit a project's architecture in the diagram or in its `.c4` sources. Invalid edits are refused with file and line.
- Removing an element from a view keeps it in the model; deleting it from the model removes it everywhere.

## Zettelkasten

Your collection of notes for reading up on topics later. Agents write them from what a thread already knows, and you read, sort and edit them in gigachad or any Markdown editor. Guide with examples: [`zettelkasten.md`](zettelkasten.md).

- **Write**: tell a coding thread "write a note about … to my zk". Agents never write one unasked.
  - The thread's own model writes in the background, and a row in the thread opens the finished note.
  - The `cheap` model tier tags the note and picks its folder, unless you name one. What it cannot place stays under "Unsorted".
- **Revise**: agents edit the note's file directly, and you edit it in the zettelkasten.
- **Find**: search terms are regular expressions separated by spaces, and all must match. Agents and the window search the same way.
  - `#raft /databases` is the tag and the folder, `#raft|/databases` either.
- **Connect**: `[[name]]` links and tags. A note lists the notes that link to it, and the graph shows all links.
- **Unread**: a new note, or one an agent revised with its file tools, is marked until opened.
- **Visuals**: Save on a plot, diagram or mind map keeps it in the project or globally. Insert puts a saved one into a canvas, a Markdown or LaTeX document or a note.
- **Storage**: Markdown files with a YAML header in `~/zettelkasten` (`ZK_ROOT`), its folders one level deep. They belong to the machine's owner, like memory.

## Memory

- Coding threads get a topic tree of facts about you in their prompt and read or save facts with tools. Chats and the other roles have no memory.
- Browse and correct it with Memory in the sidebar's settings menu (Alt+M).
- Memory belongs to the machine's owner: logins without host access have none.

## Limits worth knowing

- A reference is not a backup: when the file is gone, only its last text remains.
- Unsaved text in Neovim is lost when the tab closes or the connection drops.
- Mounting a folder makes everything in it readable, secrets included.
- A failed service is shown as failed, never as an empty result. The backend and its diagram, notebook and plugin services stop and restart together.
