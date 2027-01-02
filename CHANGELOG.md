<!-- Written on every merge: do not edit by hand. -->

# 2027-01-02

## refactor(app): keep unsaved work and give shared rules one home

*Interactive session*

- **Unsaved text is kept:** documents are saved before another file, chat or session replaces them, and stay open if the save fails. Desktop tabs come back after a restart.
- **Chats and sessions are more reliable:** a reload no longer loses your question, chats follow changes from your other devices, and sessions stopped by a usage limit resume.
- **The phone matches the desktop:** chats have the same tools and settings, `!` commands run, and session lists show merges.
- **Touch and zoom:** hidden buttons are visible on tablets, and PDFs and the repository map can be pinched.
- **Connections and updates:** the app notices dead connections after sleep, and desktop updates no longer restart it while you work.

<details><summary>What changed</summary>

- One rule decides the view of a file, one registry describes the kinds of tabs, and factory plans and tasks show the same state everywhere
- Server reads share one set of rules for time limits, retries and errors
- Code shared by phone and desktop sessions lives in `features/threads`, enforced by the linter
- A file deleted outside the app is written anew only when you save it again yourself
- Settings, models and prompts changed elsewhere reach every open window
- Migrations 0071 (synced settings) and 0072 (plan kept after a failed merge)
- Test results no longer depend on a colour terminal

</details>

## chore(git): ignore the scratch folder of agents

*Interactive session*

- Throwaway files of agents, such as browser profiles and test scripts in `.factory-scratch/`, no longer show up as new files in a session's diff

## fix(security): keep secrets out of chat sessions' shells

*Brainstorm plan chat-shells-without-secrets*

- Shell commands in your agent threads, their subagents and child sessions no longer find provider keys, the gateway token, database passwords or database URLs. The same holds for terminal sessions you continue in the app
- `!` and `!!` commands in a thread no longer find them either, so they cannot reach the model through the output
- A script that needs a key has to read it from `~/.secrets`
- Variables that are not on the allow-list no longer arrive, such as terminal colours (`GUM_*`) and those of systemd and uwsm. Desktop, graphics and toolkit variables still do
- Agent threads get this once the Pi engine service was replaced in an idle moment, `!` commands with the backend's restart

<details><summary>What changed</summary>

- `withholdsSecrets` is now on when absent, also for sessions without an agent definition; `withholdsSecrets: false` switches it off
- While variables are withheld, the engine's `bash` replaces one that another extension registers
- The allow-list lies in `packages/harness-bridge/src/handedOnEnvironment.json`, read by harness-bridge and the backend. An edit of it replaces a running engine service once idle and runs the Python tests
- This is no sandbox: a command can still read secret files or `/proc`

</details>

## style(frontend): keep all colours unchanged while typing

*Interactive session*

- Nothing fades any more while you type a message: the top bar and the sidebars keep their colours

<details><summary>What changed</summary>

- The typing fade is removed completely, with the `data-needs-user` mark that only it used
- Notifications about finished work are still held back while you type

</details>

## feat(pi): show in the chat again what was pruned from context

*Interactive session*

- The chat shows again what was pruned from the agent's context: one row per prune with the number of calls and the context before and after, e.g. `61 tool calls · ~51k → 613 tok`
- Pruned calls are hidden while their row is closed, so old calls no longer fill the chat
- Opening a row shows the summary and brings its calls back in dashed boxes where they ran, with a jump to them
- Images of pruned calls stay visible, in a box marked "pruned"

## feat(pi): keep every row of the session inbox on one line

*Interactive session*

- Every row of the session inbox is now a single line. Sessions that need you keep their group and the "!", and hovering over it still names the kind of need

<details><summary>What changed</summary>

- Git ignores `.latex-build/`, the output of LaTeX files built in the app

</details>

# 2027-01-01

## feat(diff): keep the file at the middle of the pane marked in the list

*Brainstorm plan perf-round-2027-01-01-0836*

- While you scroll a diff, the file list now marks the file at the middle of the pane, no longer the one that reached the top edge
- The list glides along and keeps the files before and after the current one in view. It stays still while its filter holds text and stops when you scroll it yourself
- A file you click in the list stays marked until you scroll or step to a search hit, even if it is too short to reach the middle
- Scrolling a long diff on a slow CPU is not smoother than before
- In agent threads, the reasoning of a message still being written stays ahead of its answer when the thread is read anew

<details><summary>What changed</summary>

- A change of the current file renders only the affected rows of the file list: 4 instead of 89 in a diff of 80 files. Production builds show no gain in dropped frames from it
- `perf/reports/2027-01-01-0836-diff-scroll.md` holds the measurements before and after, the cause of the late frames and two rejected fixes that left blank bands
- `SidePanelScroll` hands out its scroller through `scrollerRef` again, and `useFileTree` memoizes its controller

</details>

## perf(composer): keep up with dictated text while answers stream

*Brainstorm plan perf-round-2027-01-01-0836*

- Text that a dictation program types into the message box now appears without a visible stall, also on a slow computer and while an answer streams
- A long answer no longer makes the page hang for a moment when it ends
- Typing by hand is as fast as before

<details><summary>What changed</summary>

- Keys less than 20 ms apart change the editor's state at once and are drawn together in the next frame; the session view no longer renders for each key
- Engine events: a growing answer or reasoning text arrives as the new `item.appended` with only the added text. The finished item still arrives whole as `item.updated`
- An update of a streaming answer is 421 bytes instead of 7,631 at 7,000 characters, and 429 instead of 21,106 at 20,000
- `python -m perf.bench.page --only typing` measures typing by hand and in fast bursts, and compares several builds in one call; `perf/README.md` describes it
- Figures before and after: `perf/reports/2027-01-01-0836-typing.md`

</details>

## perf(previews): copy the database without the usage history

*Brainstorm plan perf-round-2027-01-01-0836*

- Live previews start without the token usage history: their database copy is about half the size and took about 4 s instead of 11 s. The whole wait for opening a stopped preview gets only slightly shorter, if at all.

<details><summary>What changed</summary>

- `preview.live` in `factory.yaml` leaves out the rows of `usage_files` and `usage_daily`; `usage_records` stays empty with them.
- To get usage figures in a preview, call `GET /api/threads/usage/report?refresh=true` on it. This reads all session files of the host and took about 45 s; the figures are gone when the preview stops.

</details>

## perf(previews): compile the page while the database is copied

*Brainstorm plan perf-round-2027-01-01-0836*

- A stopped live preview on a copied database opens sooner: its web page now compiles while the database is still being copied
  - Without a build cache the median wait fell from 21.5 s to 15.5 s; with one, the gain is about 0.5 s
- If the web page's process crashes during the copy, the preview now shows that process's own error instead of "copy interrupted"

<details><summary>What changed</summary>

- In a live preview with `database: copy`, `setup` and the processes with `keeps_running: true` start before the copy, so they must not need the database
- Database copies are restored with `synchronous_commit=off`: one copy takes a median 6.9 s instead of 8.3 s. A database server crash right after a copy can lose the end of that copy, never the source
- `perf/README.md` explains why context calls can take minutes without anything stalling, and why slow preview opens are to be counted separately

</details>

## perf(diff): show an opened diff sooner and at its final width at once

*Brainstorm plan perf-round-2027-01-01-0836*

- A long diff of a session is complete sooner when you open it while the left sidebar is shut: its lines stand at their final width at once instead of being laid out again while the sidebar opens
- The uncommitted changes of a folder show their first lines before the rest when the left sidebar is already open, instead of everything appearing late and at once

<details><summary>What changed</summary>

- `CenterCard` and the file panel share `useCenterCardWidth`: a centered tab takes its final width ahead of the opening sidebar until its own slide has ended
- `useDrawnRows` starts waiting for the rest once the patches of the first rows are read, and needs one steady frame instead of three beside a sidebar at rest
- A branch diff read again without changes keeps its list of files, so the file tree and the file sections are not rendered again
- A diff line without a comment creates fewer React elements

</details>

## fix(factory): leave out specification texts only when asked to

*Brainstorm plan perf-round-2027-01-01-0836*

- A Plans page that was already open before an app update no longer shows the specifications of ended plans as empty, so you cannot overwrite a text by accident. No reload is needed.

<details><summary>What changed</summary>

- `brainstorm.get` leaves out the specification texts of ended plans only when the caller sends `foldSpecificationTexts` beside `foldEnded`; `foldEnded` alone returns them whole.
- The Plans view sends both, and reads again with `foldEnded` alone when an older factory release refuses the new parameter.

</details>

## perf(factory): halve the Plans view's first answer and speed it up

*Brainstorm plan perf-round-2027-01-01-0836*

- The factory's Plans view opens faster: its data is ready in about 360 ms instead of 480 ms, and the first load is half as large (177 KB instead of 352 KB compressed)
- The texts of a finished plan's specifications load when you open that plan, after a short loading line
- Reload pages that were already open before this update: until then, those texts look empty there, and typing into such a field would replace the real text

<details><summary>What changed</summary>

- `brainstorm.get` with `foldEnded` leaves out `today`, `requirements` and `constraints` of specifications whose plan has ended; `brainstorm.details` answers them whole
- Ended waves are answered from a small kept file, `<factory home>/waves/index/plan-waves-*.jsonl`, which the first read after the update fills
- The keys of all ended plans change once, so parts a page has already loaded are read again
- Figures before and after: `perf/reports/2027-01-01-0916-factory-views.md`

</details>

## docs(perf): report the factory round of 2027-01-01

*Interactive session*

- Two new reports on the agent factory are in `perf/reports/factory/`: what the round of 1 January measured, and what it changed
- A factory task cost $2.37 instead of $2.81 since the last round, and a wave merged in about 62 minutes instead of 99
- Since 30 December a task costs about a third more than just before, at equal wave sizes: the cause is unknown and the next round looks for it

<details><summary>What changed</summary>

- `2027-01-01-1400-analysis.md`: key figures against the last report, cost by wave size, tool calls, regressions and how each finding was sorted
- `2027-01-01-1400-optimization.md`: per change the figure it should move, added lines and commit, the round's cost and the first wave on the new version

</details>

## feat(gates): run quick repository-wide tests when a wave's task merges

*Brainstorm plan factory-round-2027-01-01*

- A factory task whose change breaks a quick repository-wide rule, such as import order, stale sample answers or the deploy units, now gets it back when it merges into its wave, instead of failing the whole wave's landing later
- This check takes about 1 to 5 seconds longer for tasks that change factory sources, agents' contracts or deploy files. The full test run before a landing is unchanged
- Agents can read a task by name even when an unrelated wave's record is unreadable

<details><summary>What changed</summary>

- `add_repository_wide_checks` in `factory/gates.sh` (before: `add_checks_of_generated_files_and_manifests`) picks the extra tests by changed path. `.docs/agent-factory.md` lists which path runs which test
- `skills/analyze-factory/open-measurements.md` has a new entry: how many landing runs still fail on a test that the tasks' own checks could have run in seconds

</details>

## fix(factory): accept task keys as ids and answers to named findings

*Brainstorm plan factory-round-2027-01-01*

- Agents can look up a factory task by its key, such as `usage-docs`, and no longer only by its id. If several tasks fit, the answer lists them.
- Coding agents can report what became of the findings their task names, without having their hand-over refused. This does not mark a finding as fixed in the findings log.

<details><summary>What changed</summary>

- `tasks.get`, `tasks.diff` and `tasks.timeline` accept a key as `id`; for an orchestrator, a task of its own wave comes first. Actions that change a task are unchanged.
- `coder_done` accepts `finding-7`, a number listed behind the word "finding" or "findings", or a review finding's 8-character id, if the task's request names it. In a list with other words between the numbers, the later numbers are still refused.
- `skills/analyze-factory/open-measurements.md` has two new entries that count both kinds of refusal once a release with this change runs.

</details>

## fix(factory): give agents their task texts unchanged and only once

*Brainstorm plan factory-round-2027-01-01*

- Code such as `${name}` in a factory task's request or contracts now reaches the coding agent exactly as written; before, such parts arrived empty
- Reviewers, scouts, orchestrators and architects that go on after a provider's rate limit get one short line to continue instead of their whole brief again

<details><summary>What changed</summary>

- Runners are started with systemd-run's variable expansion switched off
- A rerun that has to start a new thread still gets the whole message, and the recorded context names what was really sent
- The open measurements of the agent factory recognise the plan of 2026-12-28 in the old and the rewritten history of `master`, and have two new entries for the faults fixed here

</details>

## perf(previews): reopen a stopped live preview on the data it had

*Brainstorm plan previews-keep-their-data*

- A stopped live preview that works on a copy of the development data reopens with what you entered in it, instead of waiting for a new copy
- **Replace the data by a fresh copy** in the preview's bar, or **Start with fresh data** after a failed start, gives you a new copy; it asks first. On the phone it is offered only after a failed start
- A notice above the preview tells you when its data was dropped without your request, and why: it no longer fits the changed database schema, disk space ran short, or the settings no longer ask for a copy
- Agents get a fresh copy with `open <preview address> --fresh-data` in the browser tool

<details><summary>What changed</summary>

- A complete copy is kept over stops, failed starts, crashes and reboots until its workspace ends, and takes disk space while the preview is stopped
- Below 2 GiB of free space, previews that run nothing lose their kept copies, the least recently selected first
- Before a start, the worktree's own `db/schema` steps are applied to the kept copy; one that misfits is replaced
- `POST /api/threads/{thread_id}/workspace/preview/select?fresh_data=true` starts on a fresh copy; only a start that copies writes `database-copy.log` anew

</details>

## feat(frontend): calmer session states, factory view and settings

*Interactive session*

- Sessions show one of five calm states: only working (blue) and merging or reviewing (yellow) pulse, done is a green check, and what needs you is a quiet "!"
- Finished sessions stay under Done until you read them, and reading one counts on all your devices
- The factory has one view: plans grouped in the left panel, with goals, tasks, commits and agents in the familiar tree, and the graph beside it. Both always tell the same state
- The plan graph shows how long each plan and goal has been running
- Bars, settings and switches are quieter

<details><summary>What changed</summary>

- Read marks are stored with the session in `agent_threads.read_at` instead of in each browser
- A phone marks a session read only while its page is visible
- No "Finished" notification while a session's merge is still being repaired
- The sidebar's tree draws from the same states and figures as the plan graph, its second model is gone
- Cancelled work shows a cross everywhere, and goals that only wait show a still grey ring

</details>

## feat(pi): center the agents list and show it in document chats

*Interactive session*

- The list of agents behind the cost opens centered, right above the composer
- LaTeX and notebook chats show the session's cost too, and a click on it opens the same list
- The top bar of LaTeX and notebook chats also counts running factory agents

<details><summary>What changed</summary>

- `PillPopover` can be anchored to an element around its trigger
- The agents list is never taller than the space above the composer
- Document chats read the session's factory work with the same hook as the normal chat
- The cost button is left out while a session has no cost yet

</details>

## feat(pi): show agents in the top bar only while some work

*Interactive session*

- The top bar shows agents only while some are working
- Press the cost at the composer to list all agents of a session, including waiting, failed and finished ones

## perf(app): speed up Plans view, diffs, previews and session starts

*Interactive session*

- The factory's Plans view gets its data about 25 % sooner
- Long diffs are complete sooner with the sidebar closed, and a folder's changes show their first lines sooner with it open
- A new session is prepared while you type its first message, also in folders you have not used for a day
- A stopped preview without a build cache opens in about 15 s instead of 21 s

<details><summary>What changed</summary>

- The factory keeps a small file of ended waves instead of reading every full record
- Reused workspace folders open in fewer steps, and a Pi process loads fewer files
- A preview compiles its page while the database is copied
- Performance reports of 1 January 2027 added; the later ones note what was simplified before landing

</details>

## feat(pi): show subagents and factory agents in one list

*Interactive session*

- Subagents and factory agents now share one list in the top bar, divided into two groups
- Each row shows state, title, type, and tier or model
- Agents waiting for an answer, a review or a merge are listed too
- Finished agents fold away at the bottom; failed ones stay on top
- One count for both: a spinner with the number working, a green check once all ended

<details><summary>What changed</summary>

- Finished factory agents of the last 24 hours are listed too, and a press opens their page
- The phone's subagent view uses the same list

</details>

## fix(agent-factory): keep secrets out of agents' shells and runners

*Brainstorm plan agent-shells-without-secrets*

- Shell commands of factory agents no longer see your provider keys, the gateway token or database passwords; the agents still reach their models. This holds once the Pi engine service has restarted
- The factory's gates, hooks and background runners start without these secrets too. One that needs a secret has to read it from its file
- The preview script takes only the development database password from `~/.secrets`, not everything in it
- Sessions you talk to yourself keep their full environment

<details><summary>What changed</summary>

- `packages/harness-bridge/src/handedOnEnvironment.ts` lists the environment variables that are handed on. Anything not listed is withheld, including secrets added later
- A Pi session can set `withholdsSecrets`: its `bash` commands then run without the withheld variables, while its Pi process keeps them. The factory sets it for every role
- `POSTGRES_TEST_DATABASE_URL` set in a caller's shell no longer reaches the factory's gates, which use their own throwaway database
- Limit: an extension that replaces the `bash` tool bypasses the filter, and commands can still read secret files

</details>

## feat(navigation): start the sidebar's content at the top, without a head

*Interactive session*

- The icon row at the top of the left sidebar is gone: every view starts at the top
- The button at the left of the top bar opens and closes the sidebar. With memory or another view open there, it first brings your projects back
- Memory and zettelkasten are in the settings menu, `Alt+M` and `Alt+Z` still work
- Findings show only Local and Global above the list, without a search field
- Views can no longer be pulled out of the sidebar into a floating window

<details><summary>What changed</summary>

- `SidebarHead`, the tool scope "app" and the window code of sidebar tools are removed, tools of the scope "settings" are listed in the settings menu
- A test browser's settings file that had landed by mistake is deleted

</details>

## feat(workbench): put the document in the center with its chat beside it

*Interactive session*

- LaTeX files and notebooks open in the center, with their chat in a sidebar on the right
- Switch between the PDF or cells and the editor at the top, or with `Alt+2` and `Alt+3`. A double-click in the PDF opens the editor at that line
- Any document's chat can go on with a session you started elsewhere: the clock icon lists and searches them
- Rarely used buttons sit in a menu that unfolds sideways, and `Escape` saves and closes a LaTeX file or notebook
- Running subagents show as a spinner with their number again, closer to the context use, and their list is only as wide as it needs to be

<details><summary>What changed</summary>

- One frame serves LaTeX and notebooks, and the code of the arrangement around the chat is gone
- LaTeX files no longer float as windows; Markdown files still do
- `Alt+1` closes and opens the chat, and stores a file opened in the chat's place first
- Comments sent to a closed chat wait until it is in view, and stay in the tray when it cannot open
- Pointing at a comment on a built PDF no longer marks its source lines in Neovim, as both never show at once

</details>

## docs(perf): report the waits before and after the 31 December round

*Interactive session*

- Two reports show what the performance round of 31 December changed: every wait before and after, per change with its added lines
- They also name what got no faster, and that typing in long sessions is still slow
- The cost of keeping sessions open is measured, with a recommendation for you to decide on

## perf(canvas): open, pan and draw faster on large canvases

*Brainstorm plan canvas-speed*

- Canvases open much faster: about 0.13 instead of 0.44 seconds for a small one (200 KB), and 0.23 instead of 0.59 seconds for a large one (1 MB)
- Panning a large canvas no longer freezes, and zooming it is smoother
- On a large canvas, a finished pen stroke, an undo right after it and a lasso selection show up in about half the time or less
- On the phone, large canvases pan smoothly

<details><summary>What changed</summary>

- `python -m perf.bench.canvas` times every canvas action on two sample canvases and compares frontend builds; see `perf/README.md`
- The comparison and the causes found are in `perf/reports/2027-01-01-0251-canvas.md`
- Views loaded through `hooks/lazyView.tsx` show as soon as their code is there, without React's 300 ms hold
- Two pieces of code look removable but carry the gain: the invisible boxes around the ink in `CanvasStrokeLayer.tsx` and the paused animation in the phone's `CanvasViewer.tsx`

</details>

## fix(factory): open views at once when no Pi service is running

*Brainstorm plan canvas-speed*

- The factory's task board and brainstorm open without the 5 s delay when the Pi service is not running, for example in a preview: about 0.4 s and 0.5 s instead of 5.3 s and 5.5 s
- A finished wave no longer keeps zero usage for good when it was first read while the Pi service was away

<details><summary>What changed</summary>

- `viewEngine` tries once for a running service and does not remember that none was found; `agentEngine` and `connectEngine` still wait up to 5 s for one that is starting
- `closeEngine` also waits for a view that is still connecting, so a command cannot hang at its end
- Final waves are stored, in the brainstorm cache and as kept records, only when all their agent sessions could be read in full

</details>

## feat(ui): open canvases large, with a grip and a short toolbar

*Interactive session*

- **Canvases open large** in the centre. Over a session or a document they get their own tab, so nothing is replaced
- **Grip on the top edge:** drag it or tap it to move the canvas into the left sidebar and back. There it has no bar of its own any more
- **Short toolbar:** add, pen size, colour palette, shapes, screenshot, undo and redo. Pen, highlighter, eraser and lasso are in the three-dot menu
- **Always hand-drawn,** also in exports and on the phone. The zoom percentage and the eraser hint are gone
- **Overview map** waits behind a small button in the bottom right corner

<details><summary>What changed</summary>

- Canvases no longer float as windows or dock in the right side panel
- The PDF viewer shows the same palette icon for its colours
- Views docked beside a canvas stay open as windows when it moves
- Views in the sidebar can open items in tabs, which did nothing there before

</details>

## feat(ui): one diff view, also for sessions without a worktree

*Interactive session*

- **One diff view:** sessions and projects show their changes in the same view, without the model selector on top
- **`d` in every session:** without an open worktree of its own, a session shows the uncommitted changes of the checkout it works in
- **Closing:** a × in every diff's top row, and `Escape` closes a project's diff. Closing by key saves a file you are editing first
- **Comments:** in a session they go to its agent, and each session keeps its own. Editing in Neovim and copying comments still work for a project

## test(architecture): find tree folders despite their trailing slash

*Factory task*

- A test of the architecture window passes again; nothing changes in the app.

## feat(ui): file tree reads as one calm list

*Interactive session*

- **File tree:** all rows are as large as the session names, with one row height and one indent per level
- **Structure:** no chevrons on folders; faint lines carry the tree and folders end in `/`
- **Commit state:** changed files and folders keep their coloured names, without letters beside them
- **Plus:** shows only on hover or keyboard focus, always on touch screens
- **Canvases:** stand as their own block above the files

<details><summary>What changed</summary>

- `FileTree.tsx` and `TreeGuides.tsx` carry the new look, so the changes view beside a diff has it too; it keeps its `M`, `A` and `U` letters
- The factory's plan tree keeps its old text size and lines

</details>

# 2026-12-31

## refactor(pi): open sessions straight in their chat

*Interactive session*

- **Sessions:** a click opens the chat directly, without a preview, Work panel or session log
- **Decisions:** they stand only in the agent's replies with their codes, the reporting tool is gone
- **Inbox:** open decisions no longer move a session to "Needs you"; questions, failed turns and failed merges still do
- **Factory view:** press a session with plans or waves again to open it, once more to close it; graph and analytics stay beside it
- **Phone:** no briefing above the message field

<details><summary>What changed</summary>

- Removed the `session_log` tool, its prompt, store, routes and client code
- Removed the factory action `repos.landings`, which only fed the session log
- The tables `thread_log_entries`, `thread_decisions` and `thread_topics` stay with their data, unused

</details>

## fix(perf): leave the setup question's answer time out of send figures

*Brainstorm plan perf-round-2026-12-31-1712*

- Performance records: a first message that opens the repository setup question is now timed from your answer, so your answering time no longer counts as sending time. Figures recorded earlier keep the error
- Phone: a chat no longer pulls you back to the end when you scroll up a little while it is still loading
- Agents are told of a merge conflict again when handing over a review result gets no answer, even twice in a row

<details><summary>What changed</summary>

- `NewThreadTab` restarts the `send` interaction once the setup question is settled, only for prompts and only when the question was really shown. `useSetupQuestion` exposes `isPutOff` for that, and `ask` now always shows the question
- Attachment tiles and chips read their project without following the front tab, so they should no longer render on each tab switch (not measured)
- One shared hook, `useIsOverviewShown`, tells whether a session's overview is shown

</details>

## perf(app): switch tabs and open sessions without redrawing everything

*Brainstorm plan perf-round-2026-12-31-1712*

- Switching between tabs is much faster, above all with the sidebar open
- The whole transcript of a freshly opened session is there about a second sooner
- On the phone, an opened session shows its newest messages first and fills in the older ones by itself; returning to a session is much faster
- On the phone, a session or chat keeps following its newest message when an image loads late
- A full view over the center keeps its width while it slides in together with the left sidebar

<details><summary>What changed</summary>

- Inside a tab, key handlers ask `useReadTabActive` and readers of the tab use `useSteadyTab`: `useTab` and `useTabActive` render their component on every tab switch
- Below `ReadsAfterFirstPaint`, which wraps each agent thread, the shared loading hooks send their requests only after the first paint
- Transcript pages are parsed and written off the backend's event loop; a new field of `ItemsAnswer` must also be added in `_items_response`

</details>

## perf(app): show opened diffs, files and plans sooner

*Brainstorm plan perf-round-2026-12-31-1712*

- A session's diff shows its first lines much sooner, above all with many changed files. The rest follows by itself, without scrolling
- On the phone, the first LaTeX document you open after loading the page shows its PDF in about half the time
- The plans overview opens about a third sooner while its group Landed is open
- In the LaTeX workbench on the desktop, Neovim appears about a quarter sooner

<details><summary>What changed</summary>

- A long diff draws 150 rows first and the rest once the pane keeps its width. The record `open_diff.first` marks the first lines, and `open_diff.shown` now marks the whole diff, so it is not comparable with older desktop records
- Checking access to a worktree outside the mounted folders normally no longer reads the record of every worktree. The changed files, worktree list and branch diff reads also start fewer git processes
- Neovim's socket and terminal code load while the file's text is still being read; Neovim itself still starts with the text
- `preloadPdfViewer` loads the PDF viewer and its worker while a LaTeX document is prepared on the phone

</details>

## fix(gates): end hung runs early and report a full disk as broken

*Brainstorm plan perf-round-2026-12-31-1712*

- Production builds of the web app no longer check types, which the checks before a merge already do. They finish faster and no longer refuse code those checks accepted.
- Starting the development backend now applies changed PostgreSQL settings, such as the limit of 300 connections, to a container that is already running.
- A check run that prints nothing for 10 minutes ends by itself and frees its cores, instead of holding them for up to 30 minutes.
- A full disk is reported as a broken environment instead of a failed test.
- Large check runs finish sooner when only 2 or 3 cores are free.

<details><summary>What changed</summary>

- `factory/gates.sh` exits with 75 when all steps are silent for 600 s (the desktop build is exempt), and when a failed step's log holds the system's no-space error or the script itself cannot write.
- On 2 or 3 booked cores, the Python and agent-factory suites get two workers each. The agent-factory suite orders its files by the times of the newest recorded run.
- `next build` always sets `typescript.ignoreBuildErrors`, so the TypeScript 7 check of the gates is the only one.
- `import tests` points the state home, the Pi agent folder and the memory store at paths that cannot be written. A script that writes there fails loudly.
- `run-backend.sh` runs `compose up` for PostgreSQL at every start.

</details>

## perf(genai-host): keep heavy work of one thread from stalling others

*Brainstorm plan perf-round-2026-12-31-1712*

- Chats and agent threads keep responding while another agent takes a browser screenshot or fetches a large web page
- Opening a long agent session holds up the other threads far less
- A slow disk or a stuck process on the machine no longer freezes all agent threads
- After a crash of the Pi service, a turn that had already finished no longer asks you to send it again

<details><summary>What changed</summary>

- Run `deploy/install-systemd-service.sh` once after the deploy: only then do genai-host and the Pi engine get their higher CPU weight (`CPUWeight=1000`)
- The Pi service stores its event log and running-turns record in the background: if it is killed, clients that reconnect may miss its last events, but still get the end of a turn, possibly twice
- Before rolling back to an older release after the Pi service was killed with turns running, remove `~/.pi/agent/harness-bridge/running-turns.json`: the older service probably fails to start with it (not tried)

</details>

## perf(backend): cut event loop stalls at startup and during use

*Brainstorm plan perf-round-2026-12-31-1712*

- After a restart, the app answers its first page without the long pause it used to have: the backend no longer stops for up to 3 s to build its routes. On a heavily loaded machine a short pause can remain
- With several projects open, watching their folders for changes holds up the rest of the app far less
- On a busy machine the app's backend can get CPU ahead of agents' shells, and so do the notebooks, terminals and PDF parsing it starts. This needs `deploy/install-systemd-service.sh` run once by hand after the deploy

<details><summary>What changed</summary>

- The backend builds all API routes while it starts, then keeps the objects of the start out of Python's garbage collection: a full collection right after the start takes under 1 ms instead of about 130 ms
- One backend process per host sweeps for due plans. Backends that share a state folder, such as development and production, share that sweep
- `repos.list` of the factory also answers `with_brainstorm`, and the sweep asks only those repositories. With a factory release that lacks the field it asks all of them
- `deploy/gigachad-bot.service` sets `CPUWeight=1000`

</details>

## fix(sidebar): keep asking about the branch of a removed worktree

*Brainstorm plan perf-round-2026-12-31-1712*

- After you remove a worktree in the sidebar, the question whether to delete its branch now stays until you answer or dismiss it. Before, it could vanish on its own and the branch stayed without you being asked.

## fix(perf): measure real stutter and complete desktop benchmark rounds

*Brainstorm plan perf-round-2026-12-31-1712*

- The performance report's long frames now show real stutter: time in which the page only slept no longer counts
- The page benchmark (`uv run python -m perf.bench.page`) runs its desktop rounds to the end, with Neovim on or off, and so also gives figures for diffs, plans, the task board and sending a message
- Long frames recorded before this change still hold slept time: leave those out when you compare across it

<details><summary>What changed</summary>

- A long frame with 250 ms or more not blocked gives no record; `perf/README.md` has the filter for older records
- The benchmark's `open_plans.shown` ends at the sidebar's list of all plans; the graph is opened afterwards and not part of that wait
- The open measurement on bursts of transcript reads is closed: 572k reads on 27 December, 24k on 30 December

</details>

## fix(notebook): offer text that could not be saved after closing

*Brainstorm plan perf-round-2026-12-31-1712*

- Text you typed just before closing a notebook no longer disappears without a word: if it could not be saved, or the file changed in the same place, a message shows your lines to copy
- The message also tells you when only something else, such as a cell's output, stayed unsaved
- Closing a notebook tries once more to save changes whose last save had failed

<details><summary>What changed</summary>

- `ReplacedTexts.tsx` moved from `features/editor` to `components/ui`, so that the notebook can use the message too
- `lostCellTexts` in `notebookSync.ts` finds the typed lines that a merge or a failed save loses

</details>

## fix(chat): drop the unsent draft of a deleted chat

*Brainstorm plan perf-round-2026-12-31-1712*

- Deleting a chat now also deletes the unsent text you left in its message box, on desktop and phone. A later chat with the same file name no longer opens with that old text. If you undo the deletion, your text stays.

## perf(app): poll only for what can have changed while the page is open

*Brainstorm plan perf-round-2026-12-31-1712*

- An open page now sends far fewer requests to the server in the background, most of all when many sessions are listed and little is happening
- Reports and open decisions of a session show up when they are announced, instead of at the next 3 to 5 second check
- A folder's worktree list in the sidebar is refreshed only while its row is open. When you open a row, the last known list shows at once and is then updated

<details><summary>What changed</summary>

- New route `POST /api/threads/workspaces`: the page names the version it holds of each session's workspace and gets back only the states that differ. A read slower than 1.5 s is named as late, and the page then reads it by itself
- Briefings and the open session log are read on `threads_changed` notices and when the socket opens or reopens (`lib/client/state/threadChanges.ts`), no longer on a timer
- Subagents are asked for every 3 s only while one is starting, queued or running, otherwise every 30 s during a running turn
- When the window gets the focus, changed files are read only for folders the server does not watch or whose last read failed

</details>

## fix(threads): keep agents going through engine and quota outages

*Brainstorm plan perf-round-2026-12-31-1712*

- A review's result now reaches the agent even if the agent engine or the backend goes down while it is handed over. An approved review then merges as usual
- Agents can still report their fixes for a review after their worktree was reopened
- When Claude refuses a call and its quota cannot be read, Pi moves to your next saved account that may have room, at most once a minute. It spends no API credit on that guess
- If one tool call runs very long, you may read that a review is stuck although its result still arrives

<details><summary>What changed</summary>

- `engine.inject` takes an optional `key`: a repeated call with the same key gives the session the text only once
- An account left without a readable quota rests for 5 minutes, in memory only, and never counts towards all accounts being used up

</details>

## perf(threads): start from a spare without waiting for the factory

*Brainstorm plan perf-round-2026-12-31-1712*

- A new session in a project you used recently no longer waits for the agent factory to list the repository's branches, a step that took about 150 ms on every start and now takes about 10 ms. The first start after a branch changed or the backend restarted can still take the old time.

<details><summary>What changed</summary>

- `list_targets` answers from memory while the repository's branches, default branch and registration are unchanged; whoever changes what `workspaceTargets` in the factory reads must change both
- The upkeep of the prepared threads, once a minute, also replaces one that no longer fits the repository's worktree setup

</details>

## feat(ui): map graph in its card, two fingers pan every canvas

*Interactive session*

- Two fingers on the touchpad now move every canvas: the repo map, the graph of your notes and the network map joined the diagrams and drawings
- A pinch or a mouse wheel zooms at the pointer
- The repo map moves smoothly on high-resolution screens: about 20 ms per frame where it took up to 117 ms
- The repo map's graph lies in the rounded card in the middle again, instead of running behind the sidebars

<details><summary>What changed</summary>

- One wheel gesture in `src/frontend/lib/wheelGestures.ts`, shared by the app and repo-map's own page
- Import lines and directory circles are drawn one by one instead of as huge translucent shapes
- Ctrl+wheel over the repo map zooms the map, no longer the page
- The map's drawing follows a change of the custom theme

</details>

## fix(ui): build the open decisions after an incremental type check

*Interactive session*

- Production's UI builds again, so the repo map, the factory's plan graph and analytics and the new file trees can arrive there

<details><summary>What changed</summary>

- The list of open decisions states the type of its records explicitly: TypeScript 5.9 misread it when a build reused the type check results of the previous one

</details>

## feat(ui): repo map and plan graph open inside the app's own layout

*Interactive session*

- Click the repository's name in a session's composer to open its **repo map** inside the app: file tree and search on the left, the graph as an endless canvas in the middle, the clicked file's or folder's page on the right
- The same view switches to the repository's **docs** and to the texts **agents** read from the map
- The page beside the factory's list now switches between **Work, Graph and Analytics**
- **File trees** in the project sidebar, the diff and the docs have guide lines and denser rows, like the repo map's tree
- **Escape** goes back one view at a time

<details><summary>What changed</summary>

- The map's canvas, tree and search live in `src/frontend/lib/repo-map/`; the standalone explorer imports them from there
- The backend exposes `ETag` to other origins, so an unchanged graph is not sent again
- Full views and side pages stay in the tab that opened them
- The standalone repo-map page also draws its graph as an endless canvas; the app no longer links to it

</details>

## feat(canvas): add diagrams in a hand-drawn and a clean look

*Interactive session*

- Make diagrams on the canvas: boxes, decisions, ellipses, sticky notes and attached arrows, behind one shapes button in the top bar
- Switch the same diagram between a hand-drawn and a clean look, also in architecture and factory plan diagrams
- Draw an outline or a line between two shapes with the pen and hold still: it becomes a shape or an arrow
- Lasso and eraser work on shapes and arrows too, so you can move, resize, copy or delete a group
- Find your way with a minimap and "Show everything" on the zoom level, on a more readable dark background

<details><summary>What changed</summary>

- Schema step 0069 admits shapes and connections as canvas entities
- The eraser removes a shape only at its outline, so handwriting inside it can be erased
- Shapes made with the pen have no fill: what they circle stays visible and can still be clicked
- Arrows are exact and right-angled in both looks, only outlines and text look hand-drawn
- Active tools are grey instead of blue, also in the PDF toolbar
- Text notes without a shape cannot be lassoed or erased yet

</details>

## feat(secrets): let agents sign in with approved passkeys

*Interactive session*

- Agents can create passkeys of their own and sign in to websites with them
- You approve on a card, on desktop and phone: **Once**, **Always for this site** or **Decline**
- **Settings > Passkeys and secrets** shows and changes what agents may use without asking
- Sites and access rules sync across your gigachad hosts, the keys stay in Bitwarden or 1Password
- Each host needs its own vault login before agents can use passkeys there

<details><summary>What changed</summary>

- New agent tools `use_passkey` and `create_passkey`: the key is in the browser only while the button is pressed
- New table `vault_access`, synced between hosts, the newest change wins
- Secrets allowed in the settings work beside `~/.config/gigachad/secrets.env`

</details>

## fix(pi): show a session's news first, a factory only where there is one

*Interactive session*

- **Enter:** leads from a session's calm view into the chat, also after a click on a decision. With a picked answer or typed text it sends that instead
- **Factory view:** only sessions with plans or waves have one, and it opens on their own plans. All plans are behind the factory button of the project's row, where "Plan in this chat" starts planning
- **Factory in a window:** a project's factory keeps showing that project, whichever session is in front
- **Work panel:** opens on open decisions and news, everything older is behind one `History` line
- **Calm view:** the session's composer always stays at the bottom

## feat(pi): show what waits on a calm view and in the Work panel

*Interactive session*

- **Calm view:** a session where something waits for you opens on just that: what changed since your last message and what is open, one line each, with details behind the bullet. `Enter` leads into the conversation
- **Decisions beside the chat:** open items stand on top of the Work panel instead of above the composer, and `N open` in the composer's row leads there
- **Live diff:** a session's diff follows its files by itself, fills the width and has its switches in the top row; marks in the sidebar appear faster too
- **Factory view:** only sessions with factory work open it when pressed, on their own plans; other sessions show their Work panel
- **Old reports and decisions:** each merge in the session log unfolds to the reports and answers that led to it

<details><summary>What changed</summary>

- The calm view shows only while something waits; without it the chat opens directly
- Changes in a checkout are reported within about half a second instead of up to 1.2 s
- The reload button of the diff is gone; a failed read is tried again every 2 s, and a diff in a hidden tab reads nothing
- The factory button still shows all plans of a project
- `session_log` takes no recommendation any more

</details>

## feat(ui): full views glide in as cards, factory row only promotes

*Interactive session*

- The factory in the sidebar shows only the promotion above your plans; without anything to promote the row is gone
- Full views over the chat are rounded cards with the usual gap and glide in and out, like a session's diff
- Code blocks stand out by a lighter, warm background instead of a border

<details><summary>What changed</summary>

- `CenterCard` is the shared building block of the diff and the stage
- A closed stage keeps its content until it slid away
- `--code-surface` is the new color role of code blocks; custom themes keep code readable on it
- The graph of all plans, analytics and agent docs have no button any more, their pages are still in the code

</details>

## feat(perf): link every tool call to its supervisor, wave and release

*Interactive session*

- Every recorded tool call now shows who it worked for: supervisor, wave, plan or workspace, the chat that started it, and the factory version it ran on. Past calls are filled in by the first hourly export
- The factory analysis inspects the most wasteful tool calls, compares factory versions and samples ten calls per main tool even when the figures look normal. It brings improvements to you before anything is built
- A failed factory update names every failed scenario and keeps its state for investigation
- Three causes of falsely failing factory updates are fixed. A rare hang is still unexplained

<details><summary>What changed</summary>

- New columns in the tool call records: `supervisorType`, `supervisorId`, `originSession`, `wave`, `plan`, `workspace`, `launchRelease`; unknown links stay empty
- Damaged or removed factory records are skipped by name instead of stopping the recording and the clean-up
- A process that ended but was not yet collected by its parent no longer counts as holding its lock
- Failed scenarios are kept in `~/.cache/factory-scenario-failures`, the newest ten
- Scenarios no longer leave a notification check behind, and S16 no longer depends on timing

</details>

## fix(threads): tell the user when a review or merge step is stuck

*Interactive session*

- A chat now tells you once when its review or merge step is stuck, with the reason, and keeps trying every five minutes
- A coder in a Pi terminal that keeps handing in malformed reports after reaching its output limit is stopped, and its task shows as blocked

<details><summary>What changed</summary>

- A stuck step is told after eight failures in a row; a success resets the count
- Backend workers share in PostgreSQL what was told, so there is one notice, also across a restart
- An agent engine that stays down counts as a failure of the waiting step
- New test for what the wave views leave out, and a fuller guide for adding an agent role

</details>

## feat(pi): ask for decisions in one line each at the end of the chat

*Interactive session*

- **Open for you:** what waits for you is one line each, with the agent's recommendation in it
- **At the end of the chat:** open items pile up there until you answer or reject them. Sessions open on their chat again, the separate overview is gone
- **Details on the bullet:** only where there is context to read
- **Answers:** press a line for yes or no, or for its options when there is a real choice. One press marks a to-do as done
- **Shorter questions:** agents are asked for decisions in all conciseness

<details><summary>What changed</summary>

- `session_log` needs only `code` and `question` of a decision; background, options and recommendation are optional
- The code's letter tells the kind: `D` decision, `Q` question, `A` to-do
- The inbox counts "N open"
- The history by topic stays in the session log, beside the factory view

</details>

## feat(diff): slide a session's diff in as a card of its own

*Interactive session*

- Pressing `d` slides a session's diff in over the chat as its own rounded card, with the usual gap to the sidebar
- Closing the diff or pressing Escape plays the slide back, and the chat fades in and out beneath it
- Panels you drag over the chat yourself still join the sidebar as one card

<details><summary>What changed</summary>

- A closed diff stays mounted until its panel is shut, unless the panel stays open or something else opens it
- With reduced motion turned on, the diff switches at once

</details>

## feat(pi): open sessions on an overview and log checkpoints

*Interactive session*

- **Overview first:** a session with a report opens on what is new, its open decisions and a short history by topic
- **Press again** for the chat with its factory view, once more for the chat alone. `Esc` goes straight to the chat
- **Decisions wait in the chat:** a card after the last turn stays until you answer or reject it, and news from while you were away waits there too. The panel above the message box and `Alt+B` are gone
- **Milestones instead of turns:** agents are asked to log only what matters, in the shortest line that says it all
- **Less noise:** merges fold into one row of the session log, and the note on a merge that follows no longer shows in your messages

<details><summary>What changed</summary>

- Table `thread_topics`, `topic` columns and `is_rejection_untold` (`db/schema/0067_thread_topics.sql`)
- `session_log` takes `topic` and `history`; brevity is asked for by the prompt
- `POST /api/threads/{id}/log/seen` marks reports as read, `/log/reject` closes the question the user saw and tells the agent with the next message
- `shownOverviews` and `useOverviewOnEntry` decide when the overview shows
- `pressSessionInFront` replaces `toggleFactoryOfSession`, for the inbox and the project list
- `<agent-notice>` marks text meant for the agent alone
- `logDays` removed

</details>

## feat(diff): give a session's diff the chat's place, without bars

*Interactive session*

- Opening a session's diff now hides the chat and joins the diff to the left sidebar, so it gets the whole width
- The left sidebar keeps its width while a diff is open and after it closes
- The bars above the joined diff are gone: `d` closes it, Escape or dragging its edge brings the chat back beside it
- Touch devices keep the bars

<details><summary>What changed</summary>

- A diff's list of changed files claims the sidebar as a "companion", which keeps the width of what lies beneath
- A pinned panel tab can ask to cover the center while it shows

</details>

## style(ui): soften all text like ink on paper

*Interactive session*

- All text in the app now has soft, slightly blurred edges with a faint sharp core, like ink on paper
- Emoji take on a tint of the text color around them

<details><summary>What changed</summary>

- One global rule in `src/frontend/app/globals.css` draws each letter at 40% opacity over a 0.8px blurred copy in its own color
- Not checked on a real conversation with code blocks and formulas

</details>

## feat(threads): general subagents that wake their session once

*Interactive session*

- **Ctrl+Enter** sends your message and opens the next session of the inbox. Enter sends and stays
- Agents in the app can start **subagents** on any model, e.g. Sonnet, and give each the tools it needs
- Your session **wakes once**, after its last subagent finished, and answers with all reports
- The people icon in the top bar, or the Subagents tab on the phone, lists a session's subagents with state, model and report, also after they ended
- A session's worktree is neither merged, synced nor released while its subagents work in it

<details><summary>What changed</summary>

- New `harness-bridge/subagents`: queue of 4 per session, own store, goes on after a restart of genai-host
- App sessions use it instead of the factory's scouts. The factory's own agents and Pi in a terminal keep the scouts
- Archiving or deleting a session cancels its subagents, which is repeated until they stopped
- A child session whose subagents still work does not count as stopped

</details>

## feat(sidebar): show usage details at the cursor on a percentage

*Interactive session*

- The card with reset times and API credits in the sidebar's usage section now appears right next to the cursor
- It opens only when you hover over a usage percentage, no longer over the bars
- Tapping or clicking the meters still opens it

## feat(sidebar): show usage as names and bars, details on demand

*Interactive session*

- The Usage panel in the sidebar is calmer: only provider names and their bars remain
- Hover over the bars, or tap them, to see when each limit resets and your API credits
- The Claude account in use stands beside "anthropic" and follows when gigachad switches accounts by itself
- Click that account to switch, add or remove accounts, manage API keys or spend a saved limit reset

## feat(threads): add child sessions, limit resumes and preview picking

*Interactive session*

- **Child sessions:** ask an agent for parallel work and it starts up to four sessions of its own, each in its own worktree. You can open and steer them, and the first session is woken with their results
- **Usage limits:** a session stopped by a used-up limit continues by itself once there is quota again, and shows when
- **Claude subscriptions:** accounts with a 5h window are used first, then weekly-only ones, then API credits
- **Point at the preview:** click an element in the preview and it lands in the message box for the agent
- **Go back to a turn:** later messages are now removed in the same session instead of opening a new one. Changed files stay

<details><summary>What changed</summary>

- New tools `start_child_session`, `message_child_session` and `list_child_sessions` for coding sessions, only in repositories that give sessions worktrees
- New tables for account limits, waiting threads and child sessions
- The preview gate adds a picker script to framed HTML pages. The gate restarts only with a full deploy
- Opening a session no longer loads its checkpoints, which nothing showed any more

</details>

# 2026-12-30

## fix(pi): make the briefing look like an answer card

*Interactive session*

- **Briefing:** looks like an answer card: same fill, font, text size and text colour, with no bright white titles or options any more
- **Phone:** its briefing uses the same text style

<details><summary>What changed</summary>

- `BriefingPanel.tsx` is built from chat-ui's `TurnCard` and `TurnSurface`
- `DecisionCard.tsx` and the phone's `ThreadBriefing.tsx` use the `gc-markdown` text class

</details>

## feat(perf): record every tool call and clean old sessions

*Interactive session*

- Every tool call of every agent is now recorded for good: tool, agent role, duration, size, failure and estimated cost, including past sessions
- Old tool output can be deleted from session files: from finished factory agents once a factory analysis has looked at it, from every session after a month without use
- Agents whose wave, task or workspace is still open keep everything they read
- Messages, short commands and the summaries of pruned output always stay
- The factory analysis now also judges tool calls and looks for oddities before anything is deleted

<details><summary>What changed</summary>

- `perf/tool_calls.py` records the calls with the hourly export, figures and texts in separate tables
- `uv run python -m perf.session_cleanup` counts what would go, `--delete` removes it
- `skills/analyze-factory` has the new tables and a section on tool calls
- Stored records stay complete when a session is cleaned later

</details>

## feat(pi): calm the chat: card-wide briefing and no prune traces

*Interactive session*

- **Briefing:** as wide and round as a Q&A card, floats over the chat without moving it, in the composer's colour with stronger text. All of it can be selected: dragging over an option no longer picks it
- **Pruned context:** no longer shown in the chat; pruned tool calls look like any other call
- **Conflicts in Markdown:** when you and an agent change the same lines, the agent's text shows at once and you go on typing. A message keeps your replaced lines until you copy or close it, also after the file is closed
- **`Ctrl+S`** no longer replaces an agent's text, and a conflict no longer pauses saving
- **The new UI can go live:** the Markdown tab and the second press on a session had landed, but the production build failed on a type

<details><summary>What changed</summary>

- New `features/editor/ReplacedTexts.tsx`, shown once for the app; `useRootFileDocument` hands over the replaced text through `onReplaced`
- Type annotation in `TextDocumentEditor.tsx` for TypeScript 5.9, which `next build` uses
- Options in `DecisionCard.tsx` are `role="button"` elements, so their text can be selected
- `PrunedContext.tsx` became `ContextRow.tsx`; the transcript leaves prunes out only when drawing

</details>

## feat(workbench): edit Markdown in one tab beside its chat

*Interactive session*

- **Markdown files open as one tab** in the right sidebar, with the chat beside them and no terminal. Click a block to edit it, edits save by themselves
- **Plain source:** the `<>` button in the same tab switches between the page and its Markdown text. If an agent changed the same lines, only `Ctrl+S` replaces its text
- **Markdown opened from a chat** uses the same editor, also when Neovim is turned off
- **Switching files** saves the open one first, unsaved Neovim edits in the file panel included. Markdown text that cannot be saved keeps its tab
- **Factory view:** pressing the open session again now closes it, one step at a time like `Esc`

<details><summary>What changed</summary>

- LaTeX files keep their Neovim and PDF workbench
- The Neovim command for inserting lines, used only for Markdown, is gone

</details>

## feat(pi): brief on each session and show its factory beside the chat

*Interactive session*

- **Briefing on the composer:** a small chevron left of the cost shows how many decisions are open. Click it or press `Alt+B`, pick options and send them along with your message. Also in file chats and on the phone
- **Inbox:** sessions with open decisions stand under "Needs you" with their count. Taking a waiting message back reopens the decision it answered
- **Factory view:** click an open session a second time. The inbox stays above the plan tree on the left, and the right shows running orchestrators, the history with changelogs, and the graph. On plan pages, each specification is an expander under its own name
- **`Esc`** closes one view after the other. While the factory view is open it no longer stops a running agent
- **Preview and agent browser:** previews also start for sessions whose worktree was given back. The browser tab leaves the side panel 10 minutes after the agent last used it, unless you opened it

<details><summary>What changed</summary>

- New agent tool `session_log`, with instructions to report results and decisions there and keep chat replies short
- Two new tables for the reports and decisions of a session
- New factory action `repos.landings` lists the waves and workspaces a session landed

</details>

## feat(mobile): swipe through session images in a full-screen viewer

*Interactive session*

- On the phone, tap an image in a session to see it full screen and swipe left or right through the session's other images
- A counter shows where you are, and Back closes the viewer

## feat(chat): browse image previews with the arrow keys

*Interactive session*

- Open an image in a session, chat or message draft and use the left and right arrow keys to browse the others, with a position counter

## fix(ui): stop the top bar's flicker, show meeting panels as one card

*Interactive session*

- The top bar no longer flickers between its two layouts at certain window widths
- The right panel stays perfectly still next to the chat, also on displays with fractional scaling
- A list on the left and its content over the chat now look like one card, with one shadow and a thin line between them
- With the list closed, that content keeps the same margin to both window edges
- A document joined with its editor looks like one card too

<details><summary>What changed</summary>

- Top bar: it held its button groups at a minimum width and then measured that width as needed. Now only the control that may shrink is held, and a collapsed model name goes down to its icon again
- Right panel: its room comes from the row that holds the chat and the panel, no longer from the two themselves
- New tests simulate both loops and fail on the former code

</details>

## fix(factory): let a promotion's scenarios see git history as others do

*Interactive session*

- New factory versions go live by themselves again after a landing: the end-to-end tests no longer fail during the switch

<details><summary>What changed</summary>

- The test set-up of the agent factory removes `GIT_REPLACE_REF_BASE`, so the scenarios see the same git history during a promotion as when run by hand

</details>

## feat(factory): commit messages say what changed and why, written by who did it

*Brainstorm plan factory-context-and-history*

- Commits on your branch now say what changed and why, written by the agent that did the work, without internal names or IDs of the factory
- Merging a chat uses the commit message its own agent wrote. If there is none, the app asks that agent for one instead of making one up from the diff
- The forms for a new factory task, on desktop and phone, say what is wrong with a title before the task starts, and keep the text you typed
- A finished plan lands only once it has a commit message of its own. Plans already running need their supervisor to write it

<details><summary>What changed</summary>

- `coder_done` needs `changes`, the bullets of the commit; `wave_changelog` and `architect_done` need a valid `commit`
- `waves.start`, `waves.add`, `tasks.start` and `tasks.update` refuse titles over 72 characters or with factory IDs. A wave with a goal is exempt, as its orchestrator writes the commit's title
- The plan record has the new fields `commit_title` and `commit_body`
- A workspace landing refused for its missing message has the new reason `message` in `lastLand.reason`
- The `committer` role and the tool `commit_message` are gone; stored records keep the name

</details>

## feat(factory): every role starts with the map views its work needs

*Brainstorm plan factory-context-and-history*

- Agents of the factory now start with a one-line description of every folder plus the map views their work needs, instead of having to look these up first.
- When you or an agent hand over work, you can name what the receiver should know in the new field `reads`: folders and files for a wave's task or a scout. The architect does the same for each goal.
- A path in `files` or `reads` that does not exist yet is named in the answer, so a typo shows at once instead of failing the start.
- Reviewers also start with who uses the changed code outside the change, and which tests cover it.
- Reviews and architect runs start with more text than before, so they may cost more. A ceiling keeps very large changes from filling an agent's start.

<details><summary>What changed</summary>

- `waves.start`, `waves.add`, `tasks.update`, `scouts.start` and `spawn_subagent` take `reads` (`{path, full?}`), and `architect_done` takes it per specification; the wave and scout actions and `tasks.update` answer `newPaths`.
- Named folders and files come as reduced views, with interfaces only on `full: true`. The architect gets the reduced view of every folder in its system prompt.
- Above 150,000 tokens of index and views, a brief shortens files first, then folders, then full views, and says how many. The architect's map and the users of changed exports are outside this ceiling.
- The stored state of waves has a new version and is rebuilt once from each wave's log.
- `packages/agent-factory/.docs/initial_context.md` explains what each role starts with.

</details>

## feat(repo-map): agents read the map as short, reduced or full views

*Brainstorm plan factory-context-and-history*

- Agents choose how much of the repository map they read: `short` (one line each), `reduced` (all written text) or `full` (also imports and interfaces), for many files and folders in one call
- Folders have a short ID, such as `2de30`, that agents can use instead of the path; after a move it names the places the files went to
- Descriptions of files and folders survive a plain rename, and the map marks a folder description that comes from an earlier path
- Reviewers can read the repository map too
- Every map text an agent gets or reads is logged with level, role and run; the skill `analyze-factory` tells how to query it

<details><summary>What changed</summary>

- `map_read`: `short` and `reduced` replace `summary` and `description`; views need `detail`, which has no default; `directories` and `files` can be combined; a long answer starts with its size and largest views
- `memory-store/repo-map`: `readMapViews` takes a list of `{kind, path, detail}`; views hold `note` or `overview` instead of `description`; `importsFrom`, `importedBy` and `testDirectories` hold `{path, id}`
- Map-use log: entries hold target, path, level, state and run; work outside a plan is logged in `map-use/<UTC day>.jsonl` in the factory's folder; old entries stay readable
- After a coder's turn, the factory stores the description of a renamed folder under its new path, unless it is out of date

</details>

## feat(factory): a landed plan leaves one commit per goal on the target branch

*Brainstorm plan factory-context-and-history*

- A landed plan now shows on its target branch as one commit per goal below one merge commit, instead of every commit its agents made. A wave without a plan shows as one commit
- Open work that builds on a landed goal goes on as before: the factory still knows the original commits as merged
- Ask an agent who is behind a commit or a line: the `analyze-factory` skill now describes the way to the goal, the orchestrator's decisions and the coders' sessions
- Deleting a landed branch without force is refused as "not merged". Nothing is lost, and deleting with force works

<details><summary>What changed</summary>

- Each landed plan or wave without a plan gets a local ref under `refs/factory/landed/`, which is never pushed. Git sees the original commits as merged only with `GIT_REPLACE_REF_BASE=refs/factory/landed/`, which the factory sets for its own git commands
- To merge such a target by hand into a branch that holds original commits, run `GIT_REPLACE_REF_BASE=refs/factory/landed/ git merge <target>`. Without the variable, git can report conflicts on landed goals
- `landed-commits.jsonl` in the factory's home records the plan, waves, goals, orchestrator, coders and original commits behind each newly landed commit
- Commits of landed waves no longer carry `Wave:` and `Commits:` lines

</details>

## refactor(factory): the architect takes over planning and the scout explaining

*Brainstorm plan factory-context-and-history*

- A plan's architect now also sets the links between goals of all open plans, as few as possible. The separate planner is gone.
- When an architect changes links of another plan, that plan's supervisor gets one message with the reasons and how to object.
- Goals that contradict each other are put to you in the notice of the architect's turn.
- A scout can answer in a form its caller names, and any caller can pick the big model for it.
- Reported findings are now explained by a scout on the big model. The settings no longer list an explainer.

<details><summary>What changed</summary>

- The roles `planner` and `explainer` are removed with their prompts and definitions, as are the planner's actions and the `explainer` settings key. Stored records that name them can still be read.
- `architect_done` takes the optional fields `proposals` and `goal_conflicts`.
- `scouts.start` and both `spawn_subagent` tools take `params.form`, and `tier` is `mini`, `small` or `big` for every caller.
- A scout that judges findings (`answer: finding_outcomes`) gets neither `map_write` nor `report_finding`.

</details>

## feat(ui): chat-centered workbench, snapping sidebars and sidebar modes

*Interactive session*

- **Workbench:** opening a document shows it beside the chat, with the editor open too. `Alt+1` chat, `Alt+2` document, `Alt+3` editor, `Alt+4` hides or brings back the chat
- **Snapping sidebars:** push document and editor together and they join to one surface, with the chat as a small corner icon. Pull the grip to separate them
- **Slimmer sidebar:** only memory and zettelkasten stay at the top. Factory (`Alt+P`) and findings are in the opened project, schedules in Settings
- **One way out:** `Esc` steps out of files and tools, back to the default view, and saves unsaved text before it closes a file. Canvases open on the left
- **Smoother:** the PDF and Neovim only zoom while you drag and redraw on release

<details><summary>What changed</summary>

- Choosing a file in the diff's list glides to it
- Chat, agent and worktree lists are hidden in the sidebar while Neovim is on, adjustable per device
- The document's controls lie in its bottom bar. Thinking, model, context use and theme switcher stay in the top bar
- A document opened from an agent's chat joins that chat with the first message you send beside it
- The finished build no longer draws the page twice on load
- The ocean background stands still when the browser has no graphics card, which kept about 8 processor cores busy

</details>

# 2026-12-29

## fix(workspace): keep sessions usable when target history is rewritten

*Interactive session*

- The session list keeps loading when one session's branch no longer fits its target branch, for example after the history was rewritten
- You can still write to such a session: its agent is told what is wrong and how to move its commits over
- Syncing, merging and reviewing such a session is refused with a clear reason instead of "killed"

<details><summary>What changed</summary>

- `workspaces.sync`, `workspaces.land` and `workspaces.review` refuse a branch without a shared commit with the detail `unrelatedHistory`
- A git command that fails without output is reported with its exit code

</details>

## docs(map): describe every folder and file of the repository

*Interactive session*

- Every folder and file in the repository map now has a current description, so agents find their way with fewer searches
- The pages under `.docs/map` show the new texts

<details><summary>What changed</summary>

- 101 folder overviews and 698 file notes written or renewed by scouts from the source
- Only generated pages under `.docs/map` and the module map changed, no code

</details>

## feat(repo-map): the map shows a file's tests and who uses each of its exports

*Brainstorm plan repo-map-trust*

- Agents can ask the repository map who uses each export of a file, with production code and tests listed apart, and which tests load the file. They get this only when they ask for it.
- When the map finds no user, it says that none was found, not that the export is unused, and it names the kinds of use it cannot see.
- Reading a test file or test folder in the map now says what it is, and a folder lists its shared helpers. Before, the map answered "unknown".
- The orchestrator's launch brief no longer lists the interfaces of the directories its goal names. The architect's brief keeps them.

<details><summary>What changed</summary>

- `map_read` takes `detail: "usage"` with a list of `files`. The answer is computed from the imports in the reader's own tree, and nothing new is stored.
- `memory-store/repo-map` exports `readFileUsages` and `renderFileUsages`.
- `goalMap` takes `includesInterfaces` (default true). The orchestrator's launch passes false.
- A full `map_read` of a directory also names its test folders.

</details>

## feat(repo-map): a reader sees when a map text was written for other code than its tree has

*Brainstorm plan repo-map-trust*

- A note or overview in the repository map that does not fit the code you are looking at now says it was written for other code: an earlier state or another branch. A stale overview also lists where your code differs from it
- If no overview fits your code, the map shows the closest one instead of the newest, which often came from another branch
- Agents on different branches no longer refuse each other's overviews of the same directory
- Agents are told to name the source file of a rule they write into an overview, and to treat a rule without a source as unproven
- A factory wave whose tasks are finished goes straight to its next review instead of sometimes idling for up to 10 s while the map update still runs

<details><summary>What changed</summary>

- An overview write or confirm is refused with `stale_base` only when another version already fits the writer's tree, or when `base` names no stored version. A confirm stores the text of its `base`
- The scouts of a wave's map update see `(other code)` on listed pages whose text did not fit the code the wave started from, and check those against the source instead of the diff
- Only an orchestrator turn or a task review holds a building wave back. A map update requested while another one runs follows it
- A goal no longer counts ranges such as `findings 85-90`, or a numbered list below a "Findings" heading, as findings it names
- Stored notes and overviews stay readable, their format is unchanged

</details>

## feat(factory): a brief carries the map of the directories its goal's findings are about

*Brainstorm plan repo-map-trust*

- When you hand the factory a clean-up goal that lists findings by number, the agent planning the work now starts with short descriptions of the directories those findings are about. Before, it saw only the few directories the goal happened to mention.

<details><summary>What changed</summary>

- `goalMap` (`packages/agent-factory/src/agents/context-map.ts`) builds the map part of the orchestrator's, architect's and planner's brief. For a goal with findings it shows `description` views of the directories named outside Constraints, then of those in the findings' evidence, up to 6,000 estimated tokens
- The finding log is the first `<repository>/explorations/<name>` in the goal, also inside a file path; without one, the repository's reported findings are read
- Goals without findings keep `full` views; directories named only under Constraints get a `description` view
- Recognized references are `finding-7` and `findings: 1 2 and 3`, not ranges such as `findings 85-90`

</details>

## feat(factory): start an orchestrator turn for every message

*Interactive session*

- Messages to an orchestrator now start its turn right away while its wave plans or builds, instead of waiting for the next one. Messages that arrive together share one turn
- A question from an orchestrator or coder to your chat names a command that works in every chat, with the exact question filled in
- An answer always goes to the question it names, also when several are open, and your decisions list shows it under that question

<details><summary>What changed</summary>

- `waves.message` and `tasks.message` take an optional `question`; without it the newest open question is answered, for a coder the one it waits with
- An answer to another question no longer lets a waiting coder go on
- Orchestrators of queued, blocked or reviewing waves and the planner still read messages at their next turn
- A message that comes back after more than a day starts no turn
- Orchestrators and coders are told to bundle their messages and to send no mere thanks

</details>

## fix(factory): start carried minors tasks only once their code is there

*Interactive session*

- Worktrees created in a preview's sample repository stay in the preview's own data folder instead of your `~/git/worktrees`
- Follow-up tasks for review points start only once their branch has the code they are about

<details><summary>What changed</summary>

- `GIGACHAD_WORKTREES_DIR` sets where worktrees are created, default `~/git/worktrees`. Live previews of a workspace keep the default
- A carried minors task records the commit it needs, and the wave's sync merges it in first
- Schema step 0062 drops two unused factory tables where they are empty, and eight unused columns

</details>

## refactor: drop unused decision requests and old factory support

*Interactive session*

- Calls of the memory tools have a readable row in the chat again
- After you remove a turn, the agent is told again which worktree it works in and about an open merge conflict
- The terminal tool works where the state folder's path is very long, such as in review previews
- Sample tasks in previews can show their changes
- Unused parts are gone: requests for decisions that no agent sent, and decisions agents could record themselves. "Decided for you" and "Overrule" work as before

<details><summary>What changed</summary>

- The tables `decision_asks` and `decided_entries` are dropped where they are empty; a filled one stays
- The engine's unused usage hook is removed, its protocol version is now 10
- Support for running processes of older factory releases is removed; stored history stays readable
- `factory/gates.sh` exits 75 when the Python environment is missing, instead of reporting failed tests

</details>

## fix(factory): a deploy keeps the factory and the engine in step

*Interactive session*

- The factory now updates itself whenever a package it runs on changes, not only when its own code does
- An agent start that is too old for the agent engine now fails at once and says that a retry helps. Before, it waited forever without starting
- Factory updates are no longer blocked at random by one unreliable test

<details><summary>What changed</summary>

- The deploy asks the factory which folders it runs on (`release.ts dirs`) and stops before changing production when it gets no answer
- New engine error `client_outdated` for a program older than the running engine service. Such a program no longer replaces the newer service
- The engine's protocol version is now 9, and a test fails when a method is removed without raising it
- The scripted orchestrator of the scenario tests answers the request to close its turn, as a real one does

</details>

## test(factory): the agent factory's tests share their set-up and repeat no proof

*Brainstorm plan slop-cleanup-factory*

- Nothing changes in how you use the agent factory: this is a clean-up of its tests. They now share their set-up, and rules that were proven twice are proven once

<details><summary>What changed</summary>

- Shared set-up lives in the `*-test-kit.ts` files. New ones are `plan/plan-test-kit.ts`, `pi/extension-test-kit.ts` and `stats/insights-test-kit.ts`
- Tests no longer pin the wording of agent instructions, only that each rule reaches the roles it is for
- The unused `importFindings` of memory-store is removed. Findings imported earlier stay readable
- `planJobRecords` moved to `base/job.ts` and `handedOver` to `agents/role-child.ts`, so the planner no longer imports from the architect

</details>

## fix: resolve the conflict of master merged into slop-cleanup-factory

*Brainstorm plan slop-cleanup-factory*

- fix: resolve the conflict of master merged into slop-cleanup-factory

## refactor(factory): the check script and its tests say what is true, once

*Brainstorm plan slop-cleanup-factory*

- The quick check of a change (`factory/gates.sh --changed`) now also checks the web app's types when only the diagram service's shared types changed, so such an error shows up before the merge
- The help text at the top of `factory/gates.sh` now matches what the script does, and `.docs/agent-factory.md` points to it instead of repeating it

<details><summary>What changed</summary>

- `src/c4/wire.ts` and `src/c4/layout.ts` select the frontend's type check
- `tests/test_gates_selection.py` starts the script 103 times instead of 152: 35.3 s instead of 48.5 s, measured back to back
- The gate tests for selection and reruns use the shared test helpers instead of their own copies
- Known gap: a missing `.venv` still ends the script with 1 instead of 75

</details>

## refactor(factory): the agent factory's code carries nothing it no longer needs

*Brainstorm plan slop-cleanup-factory*

- A factory card that cannot be built now says why and names its task or wave, instead of showing only a title
- A wave can no longer land twice: if the check for an earlier landing fails, the wave stops and gives the reason, and a retry finds that landing
- Failures that used to pass silently are now reported, e.g. a workspace follow-up that failed after landing, a scout that could not be stopped or a scout result that cannot be read
- The factory settings no longer show the Preview row, which had no effect
- Reload browser pages that were open before the update once, or they refuse the new wave list

<details><summary>What changed</summary>

- `waves.list` answers version 2: `tree` is gone and `unknown` stands at the top level
- The key `harnesses` in `agents.yaml` is refused as unknown, and the repository setting `preview` is gone; the `preview:` block of `factory.yaml` stays
- Messages, conflicts, stack commits, coder outboxes and inline start commands in the form of earlier releases are no longer read; `olderMessageTool` stays until the last wave using it has ended
- Launches no longer store prompt texts, and run facts no longer hold a `merge` fact; older lines are still read
- A wave's figures are kept only once its transcripts could be read; its runner retries while the agent engine cannot be reached

</details>

## test(frontend): frontend tests share their set-up and repeat no proof

*Brainstorm plan slop-cleanup-app*

- Nothing changes in the app: this only tidies up the frontend's automated tests

<details><summary>What changed</summary>

- Frontend tests share one set of stand-ins in `src/frontend/__tests__/`: `fakeSocket.ts`, `threadBackend.ts`, `threadFixtures.ts`, `tabFixtures.ts` and `unreadResources.ts`. Use these in new tests instead of writing your own
- `vitest.setup.ts` gives every test an empty, working `localStorage`, so a test needs its own only when it must behave differently
- Test cases that repeated another test's proof are gone
- The test that Alt+R leaves a loaded chat alone was removed without a replacement: it only guarded a shortcut that no longer exists

</details>

## refactor(frontend): agent chat and factory views carry nothing they no longer need

*Brainstorm plan slop-cleanup-app*

- Deleting a session also deletes the unsent text you typed for it, on desktop and phone. A desktop tab that showed the session returns to the start page
- If an agent's requests for secrets cannot be read, the thread now shows the error instead of nothing
- The factory's analytics page shows the average and peak number of running coders for all waves, and the tokens of tool results per role. A third click on a column of a wave's agents table restores the original order
- A plan's document and its tree now show the same state. An unfinished blocked wave shows as blocked in both, even if a later wave is building
- Old sessions lose some special drawing: the "Show what this answers" button, the grouped old and new text of contract changes, the `todo` badge, and the short form of ended background shells

<details><summary>What changed</summary>

- The state of waves, specifications and plans is worked out only in `planTree.ts`; the dots in `brainstormOverview.ts` are translated from it
- Shared parts now exist once: `ContextRow` for folded, injected and pruned context, `sortableTable.tsx` and `InsightCharts.tsx` for the analytics page, `AnswerField` for answering and overruling, and `formatAge` in `lib/domain/factory.ts`
- Removed: `useThread`, `BarChart`, `ShellNotices.tsx`, `freedTokensEstimated` in the frontend, and 26 `useCallback` wrappers in the composer and its previews

</details>

## test(backend): Python tests share their set-up and repeat no proof

*Brainstorm plan slop-cleanup-app*

- Nothing changes in the app: this is a clean-up of the backend's Python tests, which are now about 1,180 lines shorter

<details><summary>What changed</summary>

- Test set-up that was copied between files now has one home in `tests/support/`: agent threads, a stand-in genai-host, route clients, workspace answers, throwaway databases, performance records, and writes that compete with a save
- Tests that proved a rule a second time are gone, mostly refusals of logins without host access. `tests/test_route_access.py` proves those for all host routes
- `git` in `tests/support/gates.py` is now the one from `tests/support/git.py`: its output is stripped, and it commits as `t/t@t`
- Fake programs in the changed tests are now mostly written by `fake_command` from `tests/shell.py` and run under bash instead of sh

</details>

## refactor(frontend): shared code, editor and general features carry nothing they no longer need

*Brainstorm plan slop-cleanup-app*

- Failures now say why: the file picker names the reason it cannot show a file, the project board offers Retry when it cannot load, and the prompt editor keeps your text when a save is refused
- On the phone, a chat keeps its newest lines in view while the message field grows, diagrams and canvases move with the same touch gestures, and request cards, search fields and notes share one look
- Menus in the architecture editor open at their button instead of at the window's edge
- Token counts are shortened the same way everywhere, e.g. `1M` instead of `1000k` and `259k` instead of `258.6k`
- Markdown documents with an HTML comment, `<col>` or `<wbr>` on a line of its own can now be edited in place

<details><summary>What changed</summary>

- Canvases in the earliest format (`pages`, `imageEmbeds`, `pdfEmbeds`) are refused with an error instead of converted. Browser drafts in that format stay in localStorage
- The app reads only answers of today's factory: an answer without `version`, or a wave row without `origin`, `createdAt`, `usage` or `endedAt`, shows as an error. A deploy updates the app before the factory, so a factory view can show an error in between
- The desktop app no longer takes over a server address from localStorage. An installation set up between 19 and 21 December 2026 and not started since asks for it once
- The tab picker no longer finds a chat by the name of the document it covers
- Calls of the retired memory tools and of `workspace_agent` in old chats show as plain tool rows
- `vitest.setup.ts` provides the browser functions jsdom lacks, so app code calls them without a check. `IntersectionObserver` and `Element.animate` are left out on purpose

</details>

## refactor(storage): one file describes today's database schema

*Brainstorm plan slop-cleanup-app*

- A new database is now created from one schema file instead of 61 separate steps; an existing database that applied them all keeps its data
- A database or backup that misses some of those steps is refused at startup and stays unchanged; the error message says how to upgrade it once
- After you remove a message, an agent is told again whether it may only read the main checkout or is back in its worktree
- A lost database or agent engine connection is logged once instead of on every retry

<details><summary>What changed</summary>

- `db/schema/0057_schema.sql` replaces the steps up to 0057; later changes are still added as new numbered files, as 0058 and 0059 already are
- Never edit `0057_schema.sql` once production has recorded it: the backend would no longer start
- A database created from the new file cannot be run by a revision from before this change
- `.docs/database-setup.md` explains how to bring an older backup up to date

</details>

## refactor(backend): the Python code carries nothing it no longer needs

*Brainstorm plan slop-cleanup-app*

- A tool call that a model writes as text on a single fenced line now runs instead of showing up as text in the chat.
- After you edit or remove a turn of an agent that may only read its folder, the agent is told again that it only reads.
- An unreachable machine is logged once until its error changes or it answers again, now also when Claude keys are exchanged.
- If one entry of the model list or the quota answer is broken, the whole answer is reported as unavailable. Before, the entry was silently left out.

<details><summary>What changed</summary>

- Removed routes: `POST /api/threads/{id}/rewind` and `GET /api/factory/actions`.
- Removed request options: `archived` and `cwd` when listing threads, `role` when starting one, `dry_run` of `remove-turn`.
- Deleting chats, projects, cards and uploads, merging a branch, removing a worktree or its branch, deleting a prompt, saving the prompt order, and mounting, cloning or unmounting a folder now answer 204 without a body. Answer fields that no view read are gone from the usage report, the quota, the Pi catalog and the file search.
- Schema step 0058 renames the keys of pending follow-ups, and step 0059 removes four retired keys from the stored model defaults. Old sandbox records, chat links stored as plain strings and old model provider rows are no longer read.
- Live-change listeners share one loop and retry every second, so a long PostgreSQL or engine outage writes more errors to the log than before.

</details>

## refactor(genai-host): agent engine and small packages carry nothing they no longer need

*Brainstorm plan slop-cleanup-app*

- Event logs of agent sessions begun before 25 December are now removed after seven idle days, like all newer ones. This frees about 219 MB on this machine; the conversations stay.
- Old read-only (frozen) threads no longer show images. Their text stays readable and no image file is deleted.
- A role file that still has a `handoff:` field is refused with a message naming the field: delete the field there.
- Deploy this only when no factory process of an older release still has agents to start: such a process would wait without end.

<details><summary>What changed</summary>

- Clean-up of harness-bridge, genai-host, completion-bridge and machine-settings: unused options, leftovers of removed features, repeated helpers and repeated tests are gone.
- The Pi service no longer offers the second methods kept for newer optional fields, nor `lifecycle.closeIdleProcess`.
- Removed from harness-bridge's interface, among others: `runRole`'s `places`, `briefing` and `onHandoffUsage`, `RoleRunError`, `PiExtras.idleCommand`, `ToolContext.wake`, `status` and `notice`, the event `thread-item` and the transcript item `subagent`.
- Removed from completion-bridge: `CompletionError.body`, `Completer.close` and the entry `completion-bridge/conformance`.
- genai-host returns thread lists and frozen transcripts whole, without page cursors, and answers an array sent to the `/explorations` POST routes with 400.
- harness-bridge treats a path that runs through a file as missing everywhere: such a role file is `not_found` instead of `invalid`.
- The journal no longer notes when genai-host stalls for more than 1 s; the performance records hold every stall from 200 ms on.

</details>

## fix: resolve the conflict of master merged into slop-cleanup-app

*Brainstorm plan slop-cleanup-app*

- fix: resolve the conflict of master merged into slop-cleanup-app

## refactor(memory-store): memory store and repository map carry nothing they no longer need

*Brainstorm plan slop-cleanup-app*

- `repo-map`, `repo-map render` and `repo-map affected-tests` now say what is wrong with an argument before they print the usage. They also accept `--option=value`, e.g. `--port=4321`
- The findings panel shows the same as before, but the app no longer sends it details that it never displayed
- The outdated second repository map in `packages/memory-store/.docs/` is gone; the current one is under `.docs/map/packages/memory-store`

<details><summary>What changed</summary>

- Exports without a user are removed from the memory store:
  - `explorationTool`, `Log.render` and `Log.diff`
  - the slot pool's `priority` option
  - several `repo-map` readers and exports
- Map scouts always ask for typed answers, so an agent factory without them no longer works with `repo-map populate`
- Finding details drop `statusReason`, `session`, `chat` and `wave`; `sightings` is now a number, and the panel's categories drop `open`
- Path rules shared by the repository map live in `ts/repo_map/paths.ts`; its tests share their set-up in `module-map/test-support.ts`

</details>

## refactor(scripts): deploy, performance and diagram code carries nothing it no longer needs

*Brainstorm plan slop-cleanup-app*

- The performance report counts each moment of machine load once instead of twice, so its load figures are no longer inflated by duplicates. The first 17 hours of records no longer carry a load mark.
- Everything else is clean-up: the app, the architecture editor and deploys are meant to work as before.

<details><summary>What changed</summary>

- The diagram service and the frontend share one declaration of their types, `src/c4/wire.ts`.
- `run-backend.sh` watches the C4, Jupyter and plugin services in one place; a new test covers each of them dying during startup or later.
- `redeploy.sh` no longer carries its two finished one-time host moves. A machine that last deployed before 27 December 2026 may need its old `gigachad-bot-pi-host` service removed, or a file reset, by hand.
- `scripts/compact_stored_data.py`, the finished one-time script that shrank stored canvases and chats, is deleted.

</details>

# 2026-12-28

## chore(factory): run the landing checks as one gate

*Interactive session*

- Work lands sooner: the factory's landing checks now wait for processor cores once instead of twice
- The desktop app is still built before landing whenever a change affects it
- The factory report of 28 December is corrected: reviewers' larger context comes mostly from their newer model

<details><summary>What changed</summary>

- `merge_gates` in `factory.yaml` is the single `factory/gates.sh --reuse --with-changed-desktop`
- The next factory round also measures reviewer context by model and wave size, and has notes on what else can move its figures

</details>

## docs(perf): report the first agent factory round of 2026-12-28

*Interactive session*

- The first factory round is documented in `perf/reports/factory/`: what the agent factory wasted, and what was changed about it
- A merged task cost $2.81 after the previous factory change instead of $3.16 before, with no loss of quality found. This rests on 43 waves
- What the new fixes save is still open: the next round measures it

<details><summary>What changed</summary>

- `2026-12-28-0805-analysis.md`: key figures, findings and how each was sorted
- `2026-12-28-0805-optimization.md`: each change with its commit, added lines and the figure it should move, plus what is held for a decision

</details>

## perf(factory): commands and landings wait less for processor cores

*Brainstorm plan factory-round-2026-12-28*

- Small checks start on idle processor cores while a second full test suite waits for its turn, instead of queueing behind it
- `factory/gates.sh --with-changed-desktop` runs all checks in full and also builds the desktop app, but only when the change reaches it and every other check passed
- A wave that is retried on a branch already known to fail its checks now stops at once, instead of running its orchestrator first
- The hint on reading a long answer in parts now fits every command that uses it

<details><summary>What changed</summary>

- `core-budget.ts`: a running command that does not fit beside the waiting one counts as having to end first, so younger small commands no longer have to leave cores free for it
- `--with-changed-desktop` gives the desktop build its own time limit of 1800 s and shares recorded passes with `--changed --reuse desktop`; it is refused together with step names, tests, `--changed` or `--affected`
- `merge_gates` in `factory.yaml` is unchanged: landings still run two gates until both entries are replaced by `[bash, factory/gates.sh, --reuse, --with-changed-desktop]`

</details>

## fix(factory): waves no longer block for good or repeat finished work

*Brainstorm plan factory-round-2026-12-28*

- A wave blocked by a merge conflict goes on with `waves.retry` once its target branch has moved on. You no longer have to merge by hand: the limit of two conflict tasks now counts per target commit, not over the wave's whole life.
- When a plan's landing stops on a commit that failed its checks, the wave that repairs it starts at once instead of blocking on the same failure. With no repair wave left, the landing fails with the known failure: `gates.prove`, then `plans.finish` lands it.
- A wave started on a commit known to fail its checks blocks at once and shows that failure. `waves.retry` or `gates.prove` tests the commit again.
- After an update that adds `factory.yaml` keys, waves still running on the older release go on. You get a notice naming the keys they ignore, which can include a check.
- Waves no longer hang while recording a question, an answer or a standstill, and they rewrite their changelog entry less often.

<details><summary>What changed</summary>

- Only the runners of a wave and of its tasks set unknown `factory.yaml` keys aside, and only when another release is the current one. Tasks outside a wave, gate proofs and the places that write the file still refuse them.
- `appendWaveEvents` hands its callback `readEvents()`, which reads the wave's events without taking the lock again. Never call `readWave` inside that callback: it can wait forever for the lock its caller holds.
- A wave's merge commit no longer counts as green once a gate has failed on it.
- Merged conflict tasks alone no longer cause a new changelog turn.
- A slot record that cannot be read is now an error naming the file; before, the slot counted as free.

</details>

## fix(factory): map scouts stop repeating failed writes and moved goals tell what they lose

*Brainstorm plan factory-round-2026-12-28*

- Agents that keep the repository map current now get the full overview of every directory they may write in their first message, so they no longer have to provoke a refused write to learn its version. Whether this lowers refused calls and cost shows once new ones have run.
- When a goal is moved to another plan, the answer names the contracts it loses and the plan whose store still holds them.
- When a link or a move makes one plan wait for another, the answer says that the whole plan now waits, and for which goals.
- Six open questions about the factory's cost and waiting times are recorded with their baseline figures, to be answered once 40 waves have run on this version.

<details><summary>What changed</summary>

- `graph.apply` puts both messages into the existing `notes`; links to goals of landed plans do not count as a wait
- The closing line of a partial answer (`map_read`, `read_diff`, `tasks.diff`) says that part numbers hold only for the same list of paths
- The guidance for writing overviews names the 4,000 character limit of a description
- Write conflicts between agents are still refused, as before
- The questions and the code that counts them are in `skills/analyze-factory/open-measurements.md`

</details>

## feat(factory): intercom for every agent and weekly database backups

*Interactive session*

- Every factory agent can now send and receive messages with the intercom, reviewers and architects included. A wave's coders and reviewers can write to each other directly
- Messages reach an agent while it is working. If it has already finished, they go back to the sender instead of getting lost
- The factory data now shows whether messages arrived and questions were answered, and how long both took
- Your gigachad database is backed up every week. The newest three backups are kept

<details><summary>What changed</summary>

- New message pools per wave and per architect. Orchestrators get messages between the steps of a turn
- The chats' intercom no longer lists factory agents, and returns that come more than a day late start no turn
- In your own Pi terminal the factory's tool keeps the name `factory_message`, because `pi-intercom` already uses `intercom` there
- `figures.export` has a list `messages` without message texts, stored as a Parquet table, with a new section in the analyze-factory skill
- `scripts/backup-production-database.sh` with a systemd timer: a backup is read back before an old one is deleted, and a failed run is repeated

</details>

## docs: keep informative file headers in the saved factory clean-up plan

*Interactive session*

- The saved plan for the agent factory clean-up now says that informative file headers stay, whatever their length

## fix: repair the full gates after 53058bf5

*Factory task*

- When a plan's last wave finishes but the plan has no record, for example after it was deleted, you are told once that it cannot land.

## feat(factory): stop plans being built and delete plans of any session

*Interactive session*

- A plan that is being built has a **Stop** button: its running work ends and it moves back to Planning. Finished work is kept, and approving the plan again goes on from there
- Plans that are not being built can be **deleted** for good together with their specifications, also when another chat recorded them. Stop and delete ask once before they act
- Each plan shows only what applies to it: a plan being built no longer offers Rename or Delete

<details><summary>What changed</summary>

- New factory action `plans.stop`; a stopped or deleted plan neither lands nor is synced with its target
- Deleting a plan keeps the specifications that a goal of another plan links to
- The plan `code-cleanup-factory` is kept as `explorations/code-cleanup-factory.md`

</details>

## refactor(ui): replace hover tooltips with visible text

*Interactive session*

- Hover tooltips are gone from the app. The composer's send button and links in rendered text keep theirs
- The reason a scheduled task failed, and why a factory release can't be promoted, now stand on the page
- Click "N commits not promoted" in the factory overview to list the commits waiting for a release

<details><summary>What changed</summary>

- `title` attributes and hover-only panels were removed or replaced by visible text or accessible labels
- The hand-over column explanations, exact values in the analytics charts and the titles of the findings map's squares are no longer shown on hover

</details>

## fix(factory): let a plan belong to the session that recorded it

*Interactive session*

- A factory plan now belongs to the chat that wrote it, even if you approve it in another one: its agents, notices and questions all show up there
- When you approve another chat's plan, the approving chat is told who supervises it
- If the chat that wrote a plan was deleted, the chat that approves or changes the plan takes it over

<details><summary>What changed</summary>

- The first session on the plan record decides the owner for every way a plan starts, including automatic ones
- Waves the factory starts itself to repair a conflict or a failed landing report to the plan's owner too
- Waves that are already running keep their owner; an unreachable engine never moves a plan

</details>

## feat(eval): reviews and their translations are recorded so that their quality can be judged later

*Brainstorm plan review-records*

- Every review by the factory's reviewer is now kept for good, with its prompt, the change it saw, the model, cost, time and findings, and what became of each finding
- Translations of findings are kept too, with the exact request and answer
- The code a reviewer judged stays in git, so a review can be run again on it later
- The skill `analyze-factory` says how to judge the quality of reviews and translations, and reports how much space the records take
- The backend's hourly export fills the records; by hand: `uv run python -m perf.factory_export`

<details><summary>What changed</summary>

- New factory actions for programs: `reviews.findings` and `reviews.texts`; `figures.export` also lists workspace reviews
- Reviewed code is kept by `refs/factory/reviewed/<tree>`, and nothing in the factory deletes these refs
- Each finished workspace review adds a line to `workspace-reviews/<id>/reviews.jsonl` and keeps its own patch file
- New tables in `perf/review_records.py`; the review texts are stored split by day, so the hourly export does not rewrite old ones

</details>

## chore(factory): previews follow agent contracts, uv sync takes the lock

*Interactive session*

- An app that an agent claims for testing now restarts its agent host when only the agents' contracts changed, so it no longer runs old code

<details><summary>What changed</summary>

- `factory.yaml`: `agents/contracts/*` is in `restart_on` of the preview service `genai_host`
- `factory.yaml`: `after_merge` runs `uv sync` under `.git/packages.lock`, like its other two installs
- Comments in `factory.yaml` and `redeploy.sh` name the current paths and the current reason for the wait

</details>

## fix: resolve the conflict of master merged into typed-agent-contracts

*Brainstorm plan typed-agent-contracts*

- fix: resolve the conflict of master merged into typed-agent-contracts
- fix: the open minor findings of plan typed-agent-contracts

## refactor(agents): agent prompts rely on the typed contracts

*Brainstorm plan typed-agent-contracts*

- Rules that several factory agents share, such as when an agent asks you for a decision, now stand in one file each. You change a rule once instead of in every agent's prompt
- What an agent fills in when it hands over its result is explained only in its hand-over tool, no longer a second time in its prompt
- Scouts are no longer told both that they may and that they may not run a test or a type check: they may

<details><summary>What changed</summary>

- Shared rules are in `packages/agent-factory/protocol/<concern>.md`, and `ROLES` in `agent-roles.ts` lists which role gets which file. `agents/<role>.md` no longer holds them, so a definition used without the factory lacks them
- The meaning of hand-over fields stands in the descriptions in `agents/contracts/`. No field, type or limit changed
- Hand-overs that Pi refuses for their form now count towards the limit of three and appear as `malformed` in the figures
- The final reviewer also sees findings that a task's last review only kept open, and a rejection overturned by a ruling is labelled as approved
- A terminal card with an unknown severity name drops only that finding instead of failing to render

</details>

## feat(review): every finding is answered and settled by its id

*Brainstorm plan typed-agent-contracts*

- Review steps above the composer show a finding the agent left open as open. Until now it read as rejected.
- When the reviewer does not accept that the agent rejected a finding, you decide. The review steps say so, and the agent starts no further review until you have told it in the chat.
- A finding that is not settled stays the same finding in the next review and says why the reviewer still holds it.
- In factory waves the orchestrator decides such disputes, so a finding it waives costs no further fix round.

<details><summary>What changed</summary>

- `report_fixes` and `POST /threads/{thread_id}/workspace/fixes` take answers by finding id (`fixed`, `rejected`, `left_open`, each with a reason) plus the user's rulings. The old form by number is refused.
- `workspaces.review` takes the earlier findings as `earlier`. An older factory release refuses that parameter, so a session's second review needs the new release.
- Orchestrators have the new tool `rule_on_findings`. Its result is recorded as the event `finding_ruling`, and the reviewer's verdict is never rewritten.
- Migration `0057_workspace_review_rulings.sql` adds the columns `earlier` and `rulings` to `workspace_reviews`. Older rounds stay readable.

</details>

## feat(factory): coders hand over open points and findings left open as typed fields

*Brainstorm plan typed-agent-contracts*

- A finished task's **Handoff** tab shows a report under headings: what was done, what was found, where the coder deviated, what was not verified and what stays open. Tasks from before this release keep their old text
- Small review findings given to a clean-up task are closed only when the coder says they are fixed. One it rejects or leaves stays on the plan's list with its reason, and one it does not mention stays open too
- A commit message that breaks the rules goes back to its author with the reason, so it can be corrected. If it stays wrong, the task's or workspace's title is used and its changelog entry is dropped
- A coder stopped at its output limit now reports the state of its files and the next steps

<details><summary>What changed</summary>

- Coders and documenters hand over with the tool `coder_done`; coders and the committer write commit messages through the contract `commit_message`. Both are defined in `agents/contracts/`
- A task's log holds each accepted report as `factory-hand-over`. The lines `Handoff`, `Open points:` and `left <point id>: <why>` in a coder's prose are no longer read
- `runRoleChild` no longer takes `outputSchema` and `takeHandoff`, nor answers `handoff` and `refusal`

</details>

## refactor(review): severities are critical, high and medium everywhere

*Brainstorm plan typed-agent-contracts*

- Review findings are now called **critical**, **high** and **medium** instead of blocker, major and minor: in chat cards, the review popover, the factory's timelines and the terminal
- Critical and high reject a change, medium does not: only the names are new, the rules are the same
- Older reviews and chat cards show the new names too
- The setting for minor findings, the plan tree and newly added fix tasks now say "medium findings"

<details><summary>What changed</summary>

- Old names are translated on reading, stored records are not rewritten
- Published factory answers and `figures.export` carry the new severity values, and `submit_verdict` refuses the old ones in newly started threads
- The CSV of `waves.table` has the columns `reviewer_critical`, `reviewer_high` and `reviewer_medium` in place of `reviewer_blockers`, `reviewer_majors` and `reviewer_minors`

</details>

## feat(review): findings are translated into plain language for the user

*Brainstorm plan typed-agent-contracts*

- The review popover of a session now describes each finding's problem and consequences in plain language, based on the reviewer's full finding and the code it is about
- It can name a consequence the review itself left out
- You see the reviewer's own text until the translation is there, so the popover never waits
- The agent that fixes a finding still gets the reviewer's original, never the translation
- Lines of code around each finding now go to the cheap model's provider (today Mistral). Before, only the review's text did

<details><summary>What changed</summary>

- The cheap model answers through a tool call in the shape of the new contract `finding_translation`, and each translation is matched by its finding's id. The former text parser is gone
- genai-host's `POST /cheap/answers` now requires `contract` and returns `text` (JSON), `model` and `usd`
- `workspace_reviews` has the new columns `reviewed_tree` and `translation`, the latter with the raw answer, request, model, cost and time. `digest` is no longer written, and older ones stay readable
- `workspaces.review` answers name the git tree the review judged (`reviewedTree`)

</details>

## feat(review): findings travel typed from the reviewer to the fixing agent and the frontend

*Brainstorm plan typed-agent-contracts*

- Agents that fix review findings now get each one that blocks approval in full: what is wrong, where, how it fails and the smallest fix. Factory coders used to get only the first line.
- When a review of a session's work breaks off, the review popover now says that it could not run and why. It no longer looks like requested changes, and no fix step follows.
- The factory's card of a workspace shows such a review as `failed: <reason>`.
- The factory's review views show the failing scenario and the fix with each new finding. Older reviews and chat cards stay readable.

<details><summary>What changed</summary>

- `submit_verdict`: `claim`, `failing_scenario` and `fix` replace `text` in a finding; stored calls of the old form are still read
- Finding and severity are defined once in `agents/contracts/shapes.ts`; the Python models and published types are generated from there
- Every finding has a stable id, given by the factory
- `agent-factory/answers`: `Finding` is now the full finding; the form answered for tasks and waves is `AnsweredFinding`
- `workspaces.get` and `workspaces.list` also answer `typedFindings` and `failure`
- Database step `0055_workspace_review_failure.sql` adds the column `failure` to `workspace_reviews`; new rounds store findings as objects
- Browser API: `ReviewFinding` has `file`, `line` and `claim` instead of `place` and `text`; `workspace.review.findings` holds objects instead of strings

</details>

## refactor(memory-store): agents' answers to memory-store arrive through typed contracts

*Brainstorm plan typed-agent-contracts*

- Agents that explain findings or check the repository map now hand over their results in a fixed form. A result that does not fit is refused at once, and the agent can correct it.
- The Findings panel and the `memory-store` commands work as before, also without the factory or with an older one.

<details><summary>What changed</summary>

- `factory scouts.start` takes `answer`, the name of a contract in `agents/contracts/`. The typed value comes back as `scout.answer`, beside the report. The agents' tool `spawn_subagent` does not offer it.
- New contracts: `finding_outcomes`, `page_verdicts`, `workflow_list` and `code_findings`. memory-store takes its lists of choices from them and reads JSON blocks by the same contracts.
- `memory-store/exploration`: `readExplainerAnswer({report, answer})` replaces `parseExplainerReport(answer)`, and `explainerBrief` no longer describes the form of the answer.
- A changed contract now also redeploys genai-host and selects the checks of every package that uses the contracts.

</details>

## feat(factory): reviewer, architect and scouts hand over through typed tool calls

*Brainstorm plan typed-agent-contracts*

- Reviewers, architects, scouts and explainers now hand over their result by calling a tool. In a transcript you see that call instead of a JSON text at the end
- A faulty result, such as a blank report or a failed UI check without a screenshot, is refused while the agent still works, so it can correct it at once
- A scout or explainer that changes files in its folder now fails, and its report is not used
- Whether a plan has an architect, is approved or is parked accepts only yes or no; any other value is refused

<details><summary>What changed</summary>

- New contracts in `agents/contracts/`: `submit_verdict`, `architect_done` and `submit_report`; `shapes.ts` also holds the shared shape `decision`
- A receiver's own check stands in the receiver's module and is named in `HAND_OVER_CHECKS` and in the role's launch (`handOver.check`)
- A review that ends without a valid verdict now always has the status `malformed`; an answer that missed the schema used to read `failed`
- `brainstorm.call` lists the allowed values of `record` and `op`. In the published `GraphAgent`, the types of `tier` and `thinking` are narrowed to the known values
- `outputSchema` in `role-child.ts` stays until the committer hands over by a tool too

</details>

## fix: resolve the conflict of master merged into typed-agent-contracts

*Brainstorm plan typed-agent-contracts*

- fix: resolve the conflict of master merged into typed-agent-contracts

## feat(factory): the orchestrator hands over through typed tool calls

*Brainstorm plan typed-agent-contracts*

- An orchestrator now ends its turn by calling a tool instead of writing a JSON text. If its closing has a mistake, it is told what is wrong and can correct it in the same turn
- Waves already running when the release changes finish normally: their orchestrators keep answering by text, and those closings are checked the same way

<details><summary>What changed</summary>

- Orchestrator threads started from this release on hand over with `orchestration_done` and `wave_changelog`. Their final message reaches nobody
- Recording the same closing twice changes nothing: no decision, contract version or notice
- The changelog entry and the summary arrive as separate fields, so no marker line is parsed any more
- If a required closing is still missing after one reminder, the turn counts as ended and the wave blocks with "ended without orchestration_done". A retry does not repeat what that turn was told

</details>

## feat(agents): agents hand over through typed tool calls, the planner first

*Brainstorm plan typed-agent-contracts*

- The factory's insights, in the panel and in `factory insights`, now show per role how agents' hand-overs went: expected, accepted, missing, malformed, refused and failed. The section appears once agents have run on the new release.

<details><summary>What changed</summary>

- The planner hands over by calling its tool `planner_done` instead of ending with a JSON text. The other roles still end with a JSON text or a plain message.
- Hand-over contracts live in `agents/contracts/`: one definition gives the type, the schema and the tool. Accepted calls are stored with the agent's session.
- `packages/agent-factory/scripts/quality-baseline.ts --from … --to …` measures rejected first reviews, rounds, cost and hand-overs for a time window.
- Published answers: `insights` has a new optional section `handOvers`.

</details>

## feat(factory): the work graph is one typed schema from the agents to the panel

*Brainstorm plan typed-agent-contracts*

- The factory's work graph now gives a fixed cause for every plan, wave and task that waits or is stuck, for example a missing dependency, a conflict or failed checks, and lists what it directly waits for. Scripts and agents can act on that instead of reading the sentence
- The factory panel looks the same as before: it still shows the sentence and does not use the new cause yet

<details><summary>What changed</summary>

- Each node of the work graph has two new fields, `cause` and `waitsFor`. All existing fields stay, and no answer version was raised
- `waitsFor` only holds ids of nodes in the same answer. `plans.get` is unchanged
- The work graph's published types are now generated from schemas in `packages/agent-factory/src/answer-schemas.ts`
- A new stored reason for a blocked task reads as cause `other` until it is added to `blockCause` in `packages/agent-factory/src/task/state.ts`
- A new field on a node also has to be added to `WORK_NODE` in `src/frontend/lib/domain/factoryAnswers.ts`

</details>

## feat(types): Python models of factory and agent data are generated from their schemas

*Brainstorm plan typed-agent-contracts*

- Everything should look and work as before: this change is about how the app's server reads answers from the agent factory and from genai-host, its service for models and agents
- If one of them sends an answer the server cannot read, the error now names up to three wrong fields instead of one

<details><summary>What changed</summary>

- The server's Python models of these answers are generated from the TypeScript schemas in `packages/agent-factory/src/answer-schemas.ts` and `genai-host/src/answer-schemas.ts`; the hand-written copies are gone
- After changing a schema, run `scripts/sync-factory-answers.sh` and commit what it writes; the `openapi` step of `factory/gates.sh` fails and names each stale file
- Answers of an older factory release stay readable: fields it may lack are optional
- The models of agent threads in `src/lib/threads/engine.py` are still written by hand

</details>

## refactor(frontend): shared library and components read without explanations

*Brainstorm plan code-cleanup*

- On the phone, Back in a diagram, PDF or Markdown file leads to the folder or canvas you opened it from, also after a reload.
- Documents with formulas written as `\[…\]` or `\(…\)` can be edited in place.
- A file that can no longer be read while it is open says so instead of showing old text, and closing a notebook no longer overwrites a change someone else just made to its file.
- When the backend cannot be reached, a chat reports the error after about 30 seconds instead of about 90.
- The context popover of an agent session no longer counts context files twice.

<details><summary>What changed</summary>

- The frontend's shared library, hooks, components and `chat-ui` were cleaned up: shorter comments, clearer names and props. Traps and invariants moved to the repository map.
- `useRootFileDocument` loads by itself, keeps each path apart and refuses saves while the file cannot be read.
- Quiet reads are functions of their own (`useQuietResource` and its variants) instead of a null label.
- Answer models mark fields that are always sent as required. Some generated API types now split into `-Input` and `-Output`; the JSON sent is unchanged.
- Python and TypeScript check file ranking and model ids against shared JSON cases, and frontend tests can no longer open network connections.

</details>

## refactor(backend): Python code and its tests read without explanations

*Brainstorm plan code-cleanup*

- Moving or saving over a chat whose stored file is damaged no longer replaces it with an empty one. Merging a branch no longer drops a damaged branch below it from the list, except in a rare case. The app refuses, says why and leaves the files alone.
- Text you save in a LaTeX document is no longer lost when the app changes the same file at that moment, for example when you paste an image or rename a file it names.
- Revoking or replacing a share link ends a guest's open page at once.
- Adding a Claude account works even while Anthropic does not say whose it is. After an account switch, the usage display no longer shows the old account's quota.
- A scheduled task that is slow to start is no longer marked as failed after 15 minutes, and secret requests nobody waits for any more disappear.

<details><summary>What changed</summary>

- Python code and tests have short docstrings. Many shortcuts that comments excused are fixed at the cause; the rest keep a one-line reason.
- Renaming, moving or deleting a project or document, and preparing one for the workbench, answers 412 when it changed meanwhile. A taken name stays 409.
- In a preview, every route that changes a thread refuses threads the preview did not create, except five named routes.
- PDFs opened from projects or mounted folders are parsed one at a time across both backend workers.
- Deploy reports are named `deploys/<UTC time>-<mode>-<6 random characters>.log`, and `scripts/machine-job.sh` accepts only whole session names.

</details>

## refactor(harness-bridge): the engine and its contract read without explanations

*Brainstorm plan code-cleanup*

- When you stop a turn and a steering message arrives too late, you are now told that the agent did not get it. Before, it could vanish without a word.
- A steering message for the next turn is no longer lost when an extension rewrote it and you stop the current turn.
- Stop now also works at the moment a background result starts a turn of its own.
- On a project's board, the reason why a card could not be moved stays visible when an earlier move succeeds afterwards.
- A session is no longer listed as ended when its answer was cut off by the token limit and a tool result followed. The list now agrees with the conversation.

<details><summary>What changed</summary>

- The headers and docstrings of `packages/harness-bridge` are cut to what the code does for its caller. Traps and relations between modules moved into the repository map.
- `openMessagePools` requires `toolName`, and `MessagePools.tool` is a property instead of a function.
- `Engine.attachHooks` takes `AttachedRunHooks`, without `alsoTools`. `connectService` takes one options object.
- One rule decides how a turn ended, for both the session list and the transcript. The stored session index has version 9 and is rebuilt once.
- Errors from run hooks, usage polls, loading the model list and process signals are logged instead of swallowed.
- Memory store: moving a topic recovers after a crash, and draft files of dead processes are removed from the slot pool.

</details>

## refactor(genai-host): the service reads without explanations

*Brainstorm plan code-cleanup*

- A note search with a runaway expression is stopped after about 2 seconds with a clear message, and the app keeps answering meanwhile
- Agents now learn that a background process ended, or printed a line they were waiting for, even if gigachad was restarting at that moment
- Deleting a thread also removes its browser and the browser's stored profile; if that fails, it is tried again every minute, also after a restart
- Threads keep their plugin tools when the backend is slow to answer at the start of a turn

<details><summary>What changed</summary>

- Comments and docstrings in `genai-host` are cut to what the code does; the traps they held are now in the repository map
- Agent tools register their own start, thread deletion and shutdown work (`ToolDeps.lifecycle`), and `serveTools` wires the engine bridge in one call
- New state files: `<name>.notify-offset` beside a terminal run, `<name>.deleted` beside a browser profile
- A preview is recognised by `FACTORY_SANDBOX_ENV` alone
- A machine without the folder `frozen-threads` has no old threads; a folder without its index is still an error
- The limits of agents' browsers are defined once, in `machine-settings/browser-scope`
- A change under `pi-extensions/` alone now also type-checks `genai-host`

</details>

## refactor(frontend): the features read without explanations

*Brainstorm plan code-cleanup*

- Failed loads now show an error instead of nothing: runs of a scheduled task, worktree lists, LaTeX templates and earlier side questions
- A failed restart of a notebook kernel keeps the kernel and its variables and shows the error; a new kernel starts only when the old one is gone
- Unsent messages are safer: drafts, attachments and pasted chips stay in step between browser tabs, and a refused message comes back complete
- In Neovim, a file stays open with its unsaved edits when only the jump to a line fails
- On the phone, a project's chats are listed together with the agent sessions of its folder, even when the names differ

<details><summary>What changed</summary>

- Comments and docstrings in `src/frontend/features` and `src/frontend/app` are cut to what a caller needs; most shortcuts they excused are fixed, the rest keep a one-line reason
- Traps and invariants that stood in docstrings are now in the notes of the repository map
- New answer fields: `worktrees_path`, `max_attempts`, `new_paths` and `has_parent_diverged`; the frontend also accepts answers without them
- The Pi adapter now removes the technical wrapper from summaries of pruned context, so the engine service must be replaced for this to show
- `data-terminal` is now `data-owns-keys`; the page benchmark in `perf/bench` waits for the new name

</details>

## refactor(repo): scripts, desktop app, diagrams and performance tools read without explanations

*Brainstorm plan code-cleanup*

- `perf.follow` tells a real 0 from a day without any measured value, which now shows as a gap. Days summarised before this change still show `0 B` for missing bytes
- The browser performance report shows `-` instead of 0 where no bytes or blocked time were recorded
- `src/frontend/next-env.d.ts` no longer shows up as changed after a build, because git now ignores it. If git refuses this update because of that file, run `git checkout -- src/frontend/next-env.d.ts` once

<details><summary>What changed</summary>

- Comments and docstrings of the deploy scripts, performance tools, diagram service, desktop app, Pi extensions and the frontend's contexts and build setup are much shorter, and unclear names were replaced
- New daily performance summaries hold null instead of 0 in `bytes` and `total_ms` where no record had a value
- The Python and TypeScript recorders are tested against the same cases in `perf/record-cases.json`
- The Android release publishes the version code the APK was built with. A missing code stops the publishing
- The diagram service answers 422 instead of 500 when an edit is not an object

</details>

## fix(backend): stored choices, links and sessions survive two workers, restarts and refusals

*Brainstorm plan code-cleanup*

- Deleting a session that is open in a terminal Pi, or has a side question open there, is now refused before anything changes. The running turn, worktree and side questions stay.
- A zettelkasten note that was being written when gigachad restarted is finished afterwards, and its link appears in the thread.
- Your default models survive an update that adds or removes one.
- Replacing a PDF in the app no longer leaves the old extracted text beside the new file.
- Running terminal jobs are no longer marked as lost when tmux fails to answer. Opening a file's chat in two tabs at once gives one thread.

<details><summary>What changed</summary>

- Workbench links, workbench chats, plot files and PDF extractions are now guarded across both backend workers
- The engine has a new method, `requireDeletable`: it says whether a session may be deleted and changes nothing. An older engine service answers `outdated`, and the backend then deletes as before
- `grants.revoke` with a grant id now also drops a bound grant, as long as the tool server that issued it still runs
- A malformed workbench links file now raises an error instead of being overwritten
- Test selection ignores statement-level type-only imports

</details>

## refactor(packages): memory-store, repo map and the small packages read without explanations

*Brainstorm plan code-cleanup*

- Memory: if the app crashes while a topic is being moved, the next change to your memory finishes the move, so its subtopics no longer vanish from view
- Map viewer: a directory whose overview is plain prose now shows its whole first paragraph as the summary, not just the first line
- Models: a damaged list of Mistral plan models now hides all Mistral models and logs a warning. Before, every Mistral model was offered
- Findings panel: real read errors, such as a failing disk, are now shown instead of findings silently going missing
- Map commands: they now say why a repository could not be recorded, and `repo-map populate` no longer guesses that the factory is outdated

<details><summary>What changed</summary>

- `memory-store/repo-map`: `confirmOverview` is a call of its own, and `writeOverview` needs exactly one of `text` or `parts`
- `memory-store/repo-map`: writing or confirming a note now lists imports without content and answers `check` for them
- `memory-store/exploration`: `requestedCleanUp` answers null for names such as `.os`, `outdatedFindings` answers findings instead of ids, and the type `ExplorationStart` is gone
- `completion-bridge`: chunks with only thinking blocks no longer carry an empty `reasoning_content`
- `machine-settings` holds the one rule for a scarce machine. `scripts/machine-settings.sh scarce` prints it as true or false

</details>

## fix(factory): no race at a task's start, no skipped test and no push without its checks

*Brainstorm plan code-cleanup*

- When another machine landed work first, your landing is pushed only after its own checks passed on both landings together. If they fail, the push is refused with the reason, and your local branch keeps the landing.
- A task that is just starting no longer depends on timing: its runner always finds the task's record, and the task shows as starting instead of interrupted.
- When starting or cancelling a task or wave fails and the clean-up fails too, the error names what is left over, such as a branch or folder.
- When a landing cannot restore your checkout, the message says where your uncommitted changes are.
- A changed test setup or test configuration now runs every test suite that loads it.

<details><summary>What changed</summary>

- Checks before a push of merged landings: `gates` and `task_gates` for a lone task, the full `merge_gates` for a plan or wave, its own set for a workspace, none for a workspace landed with gates skipped. `blockingGates` is now `workspaceLandingGates`.
- While a task is being launched, a file `<id>.launch` beside its record names the launching process.
- `affected-tests` reads the bun and vitest configurations and has a new optional field `bySetup`. A setup value it cannot read selects all tests, so write setup paths as plain text.
- `factory-upstream-refused.json` also holds the kind of check, so a merge refused earlier is tested once more. Full checks before a push are recorded as `landing`.

</details>

## fix(app): no input lost and no failure hidden in chats, documents and diagrams

*Brainstorm plan code-cleanup*

- A message held above the composer now arrives exactly once, even if it holds only images or has the same words as another one. If you stop it while it is being sent, it stays listed and does not go out again by itself.
- Failed text recognition shows its error beside the text, and only recognised text can be confirmed. Attachments that cannot be read give a notice at the composer instead of a made-up answer in the chat.
- A diagram layout that cannot be read is kept and named in the architecture window. The next edit no longer deletes it.
- Failed attachments, canvas renames, pasted images, screenshots, drawing uploads and board moves now say why.
- Copy buttons for text also work over plain http, and every copy button shows when copying failed.

<details><summary>What changed</summary>

- `POST /api/threads/{thread_id}/send` accepts an optional `message_key` (mode `prompt` only). Repeating a key the session already holds answers 204 and changes nothing.
- The engine has two new operations, `sendOnce` and `sentTurn`. An older running engine service rejects them as `outdated`.
- The diagram service's model answer has a new field, `unreadableLayouts`, separate from the parse errors.
- `copyText` now lives in `chat-ui` and returns a promise that rejects when copying fails.

</details>

## docs(factory): let submit_verdict name the review severities

*Interactive session*

- Factory reviewers now take the severity names from their `submit_verdict` tool instead of a fixed list in their instructions, so the coming rename to critical, high and medium cannot contradict them

## test(factory): a leftover runner fails only the test that left it

*Interactive session*

- Factory test runs no longer jam the queue for 20 minutes and more when one test leaves a background run behind: only that test fails, and the error names what was left

<details><summary>What changed</summary>

- `packages/agent-factory/src/workspace/runner-test-kit.ts` forgets a runner that does not end within 20 s after its test, so later tests of the file neither wait for it nor fail
- Why a runner sometimes stays is still open

</details>

## docs(eval): performance and factory evaluation follow one short standard

*Brainstorm plan shared-eval*

- The weekly performance and factory rounds now follow one short standard, `.docs/evaluation.md`: how to state a figure, compare it and judge it (keep, revert or hold)
- What a later round still has to measure now stands in one file per area, `skills/analyze-performance/open-measurements.md` and `skills/analyze-factory/open-measurements.md`
- Both analysis skills tell a round to read that file first, close what can be answered, and add new questions at the end
- The open questions from the existing performance reports moved there, and the reports link to them

<details><summary>What changed</summary>

- A skill for another area can start from `.docs/evaluation.md`: it holds the terms, the form of an open measurement and the duties of a round
- `perf/README.md` says where open measurements lie, and `AGENTS.md` lists the new document and names the factory records
- Report figures, commands and baselines are unchanged

</details>

## feat(eval): the factory's figures are kept as Parquet and read with Polars, as the performance records are

*Brainstorm plan shared-eval*

- Factory analyses with the skill `analyze-factory` now read stored figures instead of fetching everything anew each time. Their reports begin with how much space the records take and how fast they grow
- The figures of finished waves, tasks, agents, reviews and gate runs are kept for good on this machine, even after the factory forgets a wave
- The backend adds new figures at start and every hour. To do it by hand, run `uv run python -m perf.factory_export`
- This starts once the factory is promoted to a release that includes this change. Until then the records stay empty
- Some medians in the analyses differ slightly from before: with an even number of values they are now the mean of the two middle ones

<details><summary>What changed</summary>

- New factory action `figures.export`: one row per finished wave, task, agent, review and gate run, from the same computations as `insights`. It is for programs and not offered to agents
- `perf.factory_records` stores and reads the tables as Parquet with Polars. Tables that hold texts go into a separate folder; none exists yet
- The records lie in `~/.local/state/gigachad-bot/factory-records`; `GIGACHAD_FACTORY_RECORDS_DIR` moves them
- New columns and new nested fields need no migration. Removing or retyping one does

</details>

## feat(factory): plan tree in the sidebar, plan pages at the right

*Interactive session*

- The factory in the left sidebar shows your plans as the familiar tree, without token columns and without sideways scrolling
- Click a plan's title to open it at the right as Tree, Graph or Details. The token figures are in that Tree
- The plan graph is calmer: neutral frames, and a plain "! Needs you" where "Building" was. Zooming out still reduces the detail
- A progress dot shows how much of a running plan or specification is done. Merge progress uses the same dot
- A plan's graph also shows the plans it is linked to. In "Graph of all plans", the first click on a card highlights its links, the second opens it

<details><summary>What changed</summary>

- `StatusDot` draws dot and arc without a gap, in one colour, pulsing together
- `PlanTree` has a slim form for the docked sidebar
- `FactoryGraphPage` is the page of all plans, and `withLinkedPlans` picks the linked ones for a single plan

</details>

## fix(factory): start long-lived processes with the user's own agent folder

*Factory task*

- Factory tool calls no longer break when the folder of the session that started the factory's background processes is deleted or rewritten.

# 2026-12-27

## fix(claude): accept any API key and look up usage less often

*Interactive session*

- Any Anthropic API key is accepted, whatever it starts with
- Claude usage is looked up less often: the regular check for a used-up account runs every 5 minutes instead of every 60 s
- The usage section is hidden in agent browsers and task previews, so they never look usage up

## fix(ui): show agent messages as one calm line with Markdown

*Interactive session*

- Messages from other agents show as one calm line with the sender, like "Pruned context"
- Opening one shows the message as formatted text, without the internal ids in its heading
- Other long notices in a session are cut to one line as well
- The phone view words and formats these messages the same way

## feat(models): fall back to API credits when Claude plans are used up

*Interactive session*

- When every Claude subscription is used up, chats, threads and factory agents go on with your API credits, and return to a subscription as soon as one has room
- Each Claude account takes its own API key: sidebar, Usage, the person icon next to "anthropic", then the key icon next to an account
- A new "api" bar shows about how much of the monthly credit is spent, estimated from gigachad's own calls
- A call that hits a limit switches account and repeats by itself, on all your machines
- Mistral calls move on to the API budget once the Vibe allowance is used up

<details><summary>What changed</summary>

- Keys are stored in the database and sent only to your other gigachad hosts that ask for them; they are never shown again or logged
- A key that Anthropic refuses (no credit, spend limit reached, invalid) rests, and the call goes on with the next key or the login
- Factory agents waiting for a limit to reset go on once credits can pay
- Agents get the key through a new Pi extension, `completion-bridge/api-credits-extension`

</details>

## docs(agents): drop the rule on checks before work is done

*Interactive session*

- Agents working in this repository are no longer told to run lint, type checks and tests before they call work done

## feat(ui): open sidebar tools as overviews with entries at the right

*Interactive session*

- Memory, zettelkasten, factory, scheduled tasks and findings open in the sidebar from one row of icons. What you pick opens at the right, as a window or as a tab
- Images from tool calls always stay visible in the chat, also those a script took but did not return
- Notes and findings are lists with more space, larger titles, tags and links instead of boxes
- Memory and scheduled tasks have one line per entry and a calm page to edit. Unsaved edits of a task are kept when you open another one
- The open entry in a sidebar is marked by brighter text only, without borders or backgrounds

<details><summary>What changed</summary>

- Any view can fill a tab, and the sidebar's views and the pages beside a tab stop loading data while they cannot be seen
- Images a script did not return are kept for new runs only, the latest 20 per script, and are not sent to the model. The result says when earlier ones were left out
- Shared building blocks: `ListRow`, `StatusCard`, `EditorPage` and the library entries
- Memory edits are refused instead of overwriting a change an agent made meanwhile, and the message stays until dismissed
- The factory offers changes only in a started chat, and a half-typed answer survives switching between a plan's specifications

</details>

## feat(threads): shorten review findings and calm the merge progress

*Interactive session*

- Review findings in the merge popover are short now: one problem and, where there is one, its implication. A click shows the reviewer's full text and the file
- Reviews from before the last update get a short summary too
- A merging session shows an arc turning slowly around its dot: the longer the arc, the more checks are done. The session list and the popover show the same dot
- The branch icon in the composer only pulses while a merge runs, without a ring

<details><summary>What changed</summary>

- The summary prompt follows the user's writing rules and asks for a problem and an implication per finding
- `ReviewFinding.title` is replaced by `problem` and `implications` in the API
- Summaries, findings and fixes go through the app's Markdown renderer
- `StatusDot` takes a `share` that draws the arc. The former filling circle is removed

</details>

## feat: switch Claude accounts at usage limits, drop deep research

*Interactive session*

- When your active Claude account is used up, gigachad switches to another signed-in account that still has quota, usually within a minute or two
- Factory agents that wait for a usage limit go on once there is quota again, instead of sleeping until the old reset date
- The canvas lasso selects a straight line once enough of its length is inside, not only when both ends are
- Renaming a notebook while its text is open in Neovim no longer breaks later saves or overwrites a file of the new name
- Deep research is removed; older chats still show its results

<details><summary>What changed</summary>

- With several hosts, only the one whose turn it is to renew logins switches the Claude account; the others take over its result
- Coders, documenters and reviewers of the factory now work with short docstrings; traps and module relations go to the repo map
- Docstrings and comments of the merge queue, the repo map's analysis and the host programs are rewritten to that rule
- Dictation records in the browser's audio thread instead of through a deprecated browser API
- PDF parsing's environment no longer installs GPT-Researcher, which removes about half of its packages
- The factory action `settings.set`, which always refused, and the always empty `waitsFor` of a plan's start are gone
- repo-map no longer hides a `.repo-map/` folder in a repository

</details>

## feat(threads): show reviews, fixes and merge progress as steps

*Interactive session*

- The branch icon fills like a clock while your work merges, and its popover shows every review, fix and merge as steps, with test counts and the time left
- Reviews are summed up in one sentence, and pointing at a problem shows its fix and the other way round
- A failed merge is tried again by its red `!`. The Diff, review and merge buttons are gone from the popover: press `d` for the diff, write "rfm" to merge
- The sidebar says why a session needs you, shows merges with their time left, and counts sessions with working subagents as running
- Attached images survive a page reload

<details><summary>What changed</summary>

- Any gate in `factory.yaml` can report progress by writing `<done>/<total> <unit>` to the file named in `FACTORY_PROGRESS`; pytest is recognised by its output
- Review rounds are stored in the new table `workspace_reviews`; agents report their fixes with the tool `report_fixes`
- New routes: `POST /api/threads/{id}/workspace/retry` and `GET /api/threads/subagents`

</details>

## feat(chat): add memory tools for host logins, keep real tool sizes

*Interactive session*

- Chats can look up, save and edit your memories, the same ones your agents use. Only logins with full access to this machine get these tools
- Each of the four memory tools can be switched off in a chat's tool menu
- Changing a tool in an older open chat no longer switches new tools off for future chats
- The Tools section of an agent session's context view keeps the real sizes when a new turn starts, and says "not measured" when there are none yet

<details><summary>What changed</summary>

- `genai-host/src/tools/chatTools.ts` holds two lists: tools for every chat, and tools only for logins with host access. The backend passes the login's access on, both for the list and for each call
- Memory changes made in a chat are recorded with the actor `chat:<id>`
- `packages/harness-bridge` keeps the prompt parts of the last context report while the session's setup is unchanged; conversation numbers of an older report are never reused

</details>

## feat(chat): let one list decide the chat tools, drop gone models

*Interactive session*

- A chat no longer starts with a model that does not exist: it shows "Select model" instead
- Sending or editing without a model keeps your text and asks you to pick one
- The chat's tool menu lists what the server really offers, and your saved on/off choices are kept
- Any tool offered to chats now shows its result in the chat, also without a card of its own

<details><summary>What changed</summary>

- `CHAT_TOOLS` in `genai-host/src/tools/chatTools.ts` is the one list of the MCP tools plain chats get; adding a name is enough
- New route `GET /api/chat/tools` answers the names on that list
- Tools without special handling get a generic outcome in `src/lib/assistant/chat_tools.py`
- `servedModel` moved to `src/frontend/lib/models.ts` and is shared by desktop and phone

</details>

## feat(frontend): toggle panel views by key and restore on close

*Interactive session*

- Closing a view in a session's side panel now brings back what was there before: the earlier tab, or the closed panel. This holds for the key, the tab's X, the left sidebar's close button and views you snapped into the panel
- New keys in a session, with the cursor outside the message field: `i` findings, `b` the agent's browser, `p` preview. `d` stays the diff. Press again to go back
- `b` and `p` only hide: the browser stays available to the agent and the preview keeps running. The preview's X still stops it

<details><summary>What changed</summary>

- `usePanelView` opens, closes and toggles a tab of the side panel; the panel itself remembers what each tab covered
- `usePlainKeys` holds the rules of all single-key shortcuts; `t` for the terminal follows them too, so it no longer reacts inside a canvas window or behind a dialog

</details>

## feat(factory): setup form for factory.yaml and a toggle key for the diff

*Interactive session*

- Starting the first coding session in a repository without a `factory.yaml` opens a setup form with all factory settings. **Save** commits only that file, **Not now** starts in the main checkout
- Mounted repositories are added to the factory automatically. Worktrees start once `factory.yaml` is committed, and its new setting `worktree` turns them off
- Sessions in added repositories without a `factory.yaml` start in the main checkout instead of failing, with a note that says why there is no worktree
- `d` opens a session's diff without opening the branch popover first. Pressing `d` again closes it and brings the side panel back as it was

<details><summary>What changed</summary>

- New factory actions `config.form` and `config.save`; the form's fields come from the factory's own tables of settings
- The setup form replaces the raw text field on the factory board and also edits an existing `factory.yaml`, keeping its comments
- The form suggests push as off while the default branch has commits that were never pushed
- Saving takes the same lock as merges, so it never collides with a landing
- Merged sessions still get a new worktree after `worktree` was turned off

</details>

## fix(ui): align the usage panel and drop the made-up 5h line

*Interactive session*

- Plans without a 5-hour limit no longer show an empty `5h 0%` line
- The account list in the usage panel is slightly indented, smaller and more evenly spaced

## feat(ui): find bar searches the area last clicked

*Interactive session*

- **Ctrl+F searches the area you clicked last**: the main area, a sidebar, the panel beside a document or a floating window. The bar sits at the top of that area
- **Ctrl+arrow** in the search bar moves it to the next area in that direction and keeps your word
- Hits are highlighted in all areas at once. The counter and Enter belong to the active one
- Clicking another area moves the bar there without scrolling anything and starts at the first hit you can see
- Opening a chat or file makes the main area active again

<details><summary>What changed</summary>

- Search areas are marked with `data-find-area`; everything outside them is the main area
- The limit of 1000 hits now counts per area
- An open dialog still limits the search to itself

</details>

## feat(previews): open a copy of the agent's page and edit task prompts

*Interactive session*

- "Open this page" in an agent's Browser panel now opens your own copy of its page, with the same open tabs and windows. What you click there no longer affects the agent; saved data stays shared
- Previews no longer restore each other's tabs, which caused "Chat history not found"
- A scheduled task's prompt is now rendered markdown with LaTeX that you edit in place, and it fills the window
- The scheduled tasks window and its open task come back after a reload
- Markdown in the task prompt and in attachment previews has equal space on all sides

<details><summary>What changed</summary>

- `LaTeXMarkdown` takes a `padding` in px
- A click below the text, or into a blank document, starts editing in every editable markdown view
- The preview gate serves `/preview-copy`, which takes a page's state only from the app's own origins
- The browser stream answers `gigachad.read_page` with the shown page's address and `sessionStorage`
- `sessionKey` keeps browser storage apart per preview, by `NEXT_PUBLIC_PREVIEW_ID` from `factory.yaml`

</details>

## fix(usage): highlight only the provider name on hover

*Interactive session*

- Hovering a provider in the usage panel now highlights only its name, without a grey background

## feat: record what the machine and the agents were doing at every moment

*Brainstorm plan perf-machine-samples*

- `perf.report --at "2026-12-27 17:40"` shows what the machine was doing at that Berlin time: load, memory, disk, kinds of processes, busiest other programs, agents with role and state, and the slowest events around it
- `perf.report --slowest --area http.request` lists the 20 slowest requests with the machine's state beside each; `--trace` shows that state too
- Database statements and waits for a database connection of 50 ms or more are now recorded, named by command and table only
- The report's mark for "slow because the machine was busy" now also works while the factory is idle
- Clock times in `perf.report` are Berlin time; `--from` and `--to` still mean UTC days

<details><summary>What changed</summary>

- New records about every 10 s: `sample.machine` (one backend per machine, never a preview), `sample.agents` (Pi service) and `sample.loop` (backend, genai-host, Pi service)
- New records `db.query` and `db.wait`, only for the process-wide connection pool
- Samples stay out of rankings and counts unless `--area sample` is given
- The `detail` of a record may now hold nested lists and maps; the stored columns are unchanged
- `perf/README.md` describes the records and how to join them by time; the skill `analyze-performance` names the new commands

</details>

## feat(previews): run picked models and show more in plot drafts

*Interactive session*

- Previews start on the cheap DeepSeek model, and any other model runs once you pick it in a model menu
- Every preview offers Haiku, Sonnet, Opus and DeepSeek, and its menus show the model that really runs
- Plot drafts show the model other slider positions too, so it can check what it could not see before
- The plot tool names overlapping and cut-off texts, so models can fix them before you see the plot

<details><summary>What changed</summary>

- Picks are kept per preview by genai-host (`/preview/models`) and hold after a restart; copied chats, roles and requests that merely name a model are no pick
- All model menus use one hook, `usePreviewModels`: chats, agent sessions, scheduled tasks, default models and the phone
- In a preview the model list includes the models of `settings.models` in `factory.yaml`
- `show_plot` states its drawing size, and the error for a too large figure names its size and the limit

</details>

## fix(ui): closing the find bar leaves the view where it is

*Interactive session*

- Closing the find bar with Esc no longer moves the page: you stay exactly where you were reading
- A collapsed card the find bar opened stays open if you are looking at it when you close the bar. Cards out of view still collapse again

<details><summary>What changed</summary>

- Conversation columns have a separate step for the end of a search, which collapses a turn only when it is out of view and holds the visible turn in place

</details>

## feat(usage): one meter per limit; drop the unused OMP adapter

*Interactive session*

- The usage panel shows one line per limit, each with its own bar, and more compact spacing
- Anthropic keeps a 5-hour bar (0%) while no session is running
- The account icon appears on hover, and the account list opens right under the provider name
- Reset times show on the limit's own line when you expand a provider

<details><summary>What changed</summary>

- The unused OMP completion adapter and its addresses are removed; completions run through Pi only

</details>

## docs(perf): add reports of the performance round 2026-12-27 15:23

*Interactive session*

- Performance round 2026-12-27: the Plans view opens about 30 % faster (660 -> 463 ms)
- The reports `perf/reports/2026-12-27-1523-analysis.md` and `-optimization.md` record the measurements, changes and what was rejected or held

## feat(ui): find bar on Ctrl+F searches everything the page shows

*Interactive session*

- **Ctrl+F** opens a find bar below the top bar that searches everything the page shows, with a hit counter. Enter and Shift+Enter step through the hits, Esc closes it
- In chats and code sessions it also searches **collapsed cards** and older turns: the card of a hit opens while you look at it and collapses again afterwards
- On a canvas or diagram the view **glides to the hit**
- It works inside notebooks too, in place of JupyterLab's own search. Terminals and Neovim keep their Ctrl+F

<details><summary>What changed</summary>

- Hits are painted with the CSS Custom Highlight API, so the page itself stays untouched
- Not found: tool output and reasoning in collapsed cards, turns behind a folded context row, text an editor has not drawn yet, embedded pages
- With more than 1000 hits, the bar keeps those around the text on screen

</details>

## perf: brainstorm.get faster for the Plans view

*Brainstorm plan perf-round-2026-12-27-1523*

- The Plans view loads noticeably faster: the read it waits for takes about 455 ms instead of about 660 ms, and shows the same content
- `/factory cancel` now also ends the task's scouts, which used to keep running until they finished by themselves

<details><summary>What changed</summary>

- `brainstorm.get` lists the wave links once for all plan stores, and reads plan looks and commit titles side by side
- `planStoreWaves` and `listWavesByStore` answer waves without their events (`FoldedWave`); code that decides from events reads them with `readWave` or `listWaves`
- The streaming benchmark's sample session changed slightly and now holds 154 nested calls, so its new figures do not compare directly with older ones

</details>

## perf: cut module load of each factory CLI read

*Brainstorm plan perf-round-2026-12-27-1523*

- The Plans view and the task board get their factory data slightly sooner: each read starts about 30 ms faster. This takes effect once a factory release with this change is promoted.

<details><summary>What changed</summary>

- `factory <action> - --call` loads only the called action's namespace instead of all 20. The one list of namespaces is in `src/actions/action-loading.ts`, and a new namespace or action name prefix is added there.
- `ACTIONS` in `core.ts` is still the complete table, ready as soon as it is imported.
- The import rule in `src/area-order.test.ts` now also allows late relative imports in `src/actions/`, `src/cli.ts`, `src/wave/coder-delivery.ts` and `src/wave/wave-task-steps.ts`, not only in `src/pi/`.

</details>

## perf: streaming in long sessions without whole-transcript work per frame

*Brainstorm plan perf-round-2026-12-27-1523*

- Nothing changes in the app: streaming in long agent sessions was measured and is fast enough, so it was not reworked.
- A new benchmark shows what each screen update costs while an answer streams into a session of about 4,600 items.

<details><summary>What changed</summary>

- New benchmark `src/frontend/features/pi/__tests__/streaming.bench.tsx`. Run it from `src/frontend` with `NODE_ENV=production npx vitest bench --run features/pi/__tests__/streaming.bench.tsx`
- `perf/README.md` explains how to run and read it. It runs without the React Compiler, so use it to compare commits, not to read absolute times

</details>

## perf: stop periodic re-reads of unchanged Pi sessions

*Brainstorm plan perf-round-2026-12-27-1523*

- Nothing changes in the app: this investigation of repeated reads of old agent sessions ended without a code change

<details><summary>What changed</summary>

- Cause: the app lists the factory's waves about every 11 s, and each listing reads old sessions without an activity marker in full
- A cache rule for these sessions was built, measured and removed again, because they should drop out of the 24-hour listing by about 02:17 UTC on 2026-12-28

</details>

## fix: brainstorm editor must not overwrite newer text

*Brainstorm plan perf-round-2026-12-27-1523*

- Saving a brainstorm text in the Factory panel no longer overwrites a newer version that was written while you had it open. The save is refused, the card or document shows what changed, and your typed text stays in the editor.
- To save after such a conflict, copy your text, press Esc, reopen the field and put your change in again.

<details><summary>What changed</summary>

- `BrainstormCards.tsx`: the rename, text and lines editors remember the item as it was when they opened. If the edited field's text has changed since, the save sends that older `seq`, so the factory refuses it; otherwise it sends the current one.
- `InlineText.tsx`: new optional `onOpen`, called when a click or Enter opens the editor.

</details>

## perf: intercom members without reading the whole session log

*Brainstorm plan perf-round-2026-12-27-1523*

- Supervisor sessions that have started many separate tasks now get their intercom member list faster and with far less disk reading. What the list shows and how messages are delivered stay the same.

<details><summary>What changed</summary>

- `lastFactoryState` reads a task's session log backwards from its end and stops at the last recorded state, through the new `lastSessionEntry` in `packages/agent-factory/src/agents/agent-runs.ts`. Its other callers use the new read too.
- A read that returns fewer bytes than asked for throws an error, so it is never taken for "no state".
- `message-pools.md` now tells pool owners that one tool call asks `members` once for every seat of the caller.

</details>

## fix: tasks.cancel takes the task lock before cancelling scouts

*Brainstorm plan perf-round-2026-12-27-1523*

- Cancelling a factory task that is busy, for example because you are working on it in your own Pi, no longer stops its scouts. They keep running until the cancel really takes effect.

## feat(usage): redeem Claude limit resets and bill chats to active account

*Interactive session*

- Spend a banked Claude limit reset from the Usage panel: ⚡ marks `anthropic` when the active account has one
- Switching the Claude account now applies to chat billing from the next request
- Usage rows show every limit (e.g. `5h 55% 7d 96%`), and the collapsed header no longer shows a percentage
- An account icon beside `anthropic` opens the account list below the row

<details><summary>What changed</summary>

- genai-host sends all completions through Pi instead of routing Anthropic through OMP's separate login
- New `POST /api/provider-usage/reset`, refused if the account was switched in the meantime; an unconfirmed reset is retried under the same request id

</details>

## feat(ui): widen light theme levels and soften the composer's edge

*Interactive session*

- The light theme is less bright, and background, sidebar, cards and menus are easier to tell apart
- The composer's shadow is much softer in both themes
- The composer's outline in light theme is a quiet hairline instead of a dark line

<details><summary>What changed</summary>

- Light surface levels are now 94.8%, 97.6% and 100% lightness (before: 96.5%, 98.5%, 99.8%), also in the custom theme defaults and the code map viewer
- The faintest greys and the warning color are slightly darker in light theme to stay readable
- PDFs shown on light paper in dark mode get slightly darker paper
- The composer has its own line color, `--composer-line`

</details>

## feat(plots): report-ready colors, clearer errors and tolerant edits

*Interactive session*

- Plots fail far less often: small slips in an edit are understood, and models learn what went wrong and when to start over
- A plot that would crash in your browser is no longer passed off as finished
- Plots are designed for light mode, ready for reports. In dark mode the app inverts their colors, so text stays readable on every box. Color scales are never changed
- Copy and Download give you the plot in its original colors on white, also in dark mode, exactly as you left it: zoom, buttons and sliders included
- Larger plots fit, up to 16 MB

<details><summary>What changed</summary>

- `genai-host/src/tools/edits.ts` holds the text edits shared by `show_plot` and `show_widget`: other indentation, closest lines in a refusal
- A figure Plotly itself fails on is a failed draft (422); an image that cannot be drawn for another reason, e.g. an unreachable map server, is not (503)
- Only `fig` counts as a script's result; slow scripts name their line; traces no animation frame changes are sent once
- A note tells the model how Plotly measures marker angles when a draft has rotated markers
- `plotTheme.ts` has one inversion for all colors on dark cards, which keeps the proportion of every contrast; color scales and what is drawn on them stay as written
- An exported plot takes over every difference between what Plotly was given and what it holds now

</details>

## perf(tests): replace fixed waits in the gates and the factory

*Interactive session*

- A stopped wave whose map update is still running now ends right after it, instead of sleeping up to 10 s
- Small `factory/gates.sh` runs start faster: a minimal one takes about 55 ms instead of 240 ms
- The factory notices news, finished steps and ended processes sooner
- Full test runs are slightly faster: about 120 s instead of 126 s, averaged over two runs each

<details><summary>What changed</summary>

- `factory/gates.sh` and its owner process wake each other over named pipes instead of polling
- Long Python test files start first, and files that mostly wait are spread over the workers test by test (`conftest.py`)
- Shorter polls in `packages/agent-factory`, and a tests-only `FACTORY_ENGINE_WAIT_MS`
- New regression test for the wave runner's wait
- Known: `tool-server.test.ts` still fails now and then, with the old code too

</details>

## feat(ui): set the composer's color between question and answer

*Interactive session*

- The composer's color now sits halfway between your message and the assistant's answer, so it is slightly lighter in dark mode
- The same color applies on the phone and in the light theme

## feat(ui): give the composer its own color level and drop its hint

*Interactive session*

- The composer stands out over the Q&A cards: it has its own dark color level, a quiet hairline and a stronger shadow
- It looks the same in chats, Pi sessions, the agent panel and on the phone, and follows the light theme
- The "Message" hint in the empty composer is gone. Specific hints such as "Answer" stay

<details><summary>What changed</summary>

- New color token `--composer` in `globals.css`, halfway between the page background and the first surface
- Screen readers still announce the field as "Message"

</details>

## feat(findings): let agents report wishes for tools

*Interactive session*

- Agents can report a **wish** as a finding: a new tool, or an addition to an existing one, that would have made their work easier
- Wishes appear as their own group in the findings panel, with what the agent had to do instead
- Tools that fail are now named explicitly as something to report under **friction**

<details><summary>What changed</summary>

- New default category `wish` for factory agents, and for all agents of this repository through `categories_findings` in `factory.yaml`
- The explainer has a rule for wishes: it keeps one that other agents would gain from too, and closes one that an existing tool already covers
- The performance report asks the next round to compare the new context pruning with the week before

</details>

## feat: biweekly and monthly tasks, answers survive a later prune step

*Interactive session*

- Scheduled tasks can repeat **Biweekly**: pick a weekday and a time, the first run is the next such day
- Scheduled tasks can repeat **Monthly**: pick a day from 1 to 28 and a time
- Agents can set up biweekly tasks too: just ask for "every other Monday at 9"
- An answer stays an answer when the agent tidies up its context right after it

<details><summary>What changed</summary>

- `scheduled_tasks` has a new column `biweekly`, valid with a cron of one weekday and time
- harness-bridge recognises the note `context-prune-note` of pi-context-prune, in the transcript and in the session list, whose index is rebuilt once
- Context injected after that note, e.g. a finished background process, lets the turn's end follow its messages again

</details>

## feat(plots): number drafts, change them by edits and show each to users

*Interactive session*

- You see every draft of a plot as an image in its tool call, in chats and in agent sessions
- One answer no longer fills up with unfinished versions of the same plot: if a model forgets to show its plot, you get only its latest draft
- Chats on the phone now show plots, before there was only a line of text
- Models can make small changes to a plot without writing it again, and may draft as often as they need

<details><summary>What changed</summary>

- `show_plot` numbers its drafts: `draft: N` shows one, `draft: N` with `edits` changes one, a `script` starts a new one
- Failed scripts get a number too and can be repaired by an edit
- Successful drafts no longer count towards the 12 tool calls of a chat answer, failed ones do
- Figures leave the sandbox compressed, so that normally our own limit of 8 MB applies
- `fig` alone is enough as a script's result, and long value lists in Plotly errors are shortened

</details>

## feat: quiet focus ring, new file mount picker, browser quoting fix

*Interactive session*

- Keyboard focus shows a thin grey ring instead of a near-white outline, everywhere in the app.
- "Add file mount" is now one path line over the folder list: up, path, **Add**.
- The provider search in the model menu has the same look, with a soft fill on the selected row.
- Agents' browser commands keep quotes and backslashes, so selectors and scripts no longer fail or return wrong results.
- Agents are now told to script known browser paths with codemode.

<details><summary>What changed</summary>

- One `:focus-visible` ring in `globals.css` replaces the per-control ring classes.
- Browser tool: `eval` takes the rest of the line as its script, `[...]` selectors pass unchanged, and inside `"..."` a backslash only escapes `"` and `\`.
- The tool description advises `find role` over `find text`.

</details>

## docs(perf): add the first performance report as a baseline

*Interactive session*

- The first performance report lies in `perf/reports/`: how long you wait for new sessions, long sessions, the Plans view and the task board today
- The scheduled rounds compare with it from now on, so slowdowns show up and progress can be followed over time

## feat(ui): unify floating windows and pop-ups, drop white buttons

*Interactive session*

- Every window and pop-up now has the same header: icon, title and a close button.
- Large windows take the shape of your app window, on any screen. This includes Memory, Scheduled tasks and gigachad network.
- Text fields look the same in every window, so Scheduled tasks no longer shows black fields on grey.
- No more white buttons: main actions have a dark raised fill with light text.

<details><summary>What changed</summary>

- `FloatingWindow` is the one base of windows and pop-ups: callers give a title, icon and actions and pick a named variant, without style classes.
- The `Dialog` component is gone. `ConfirmDialog` is built on `FloatingWindow`.
- New `button-primary` style in `globals.css` for main actions.

</details>

## feat(factory): agents resume when the rate limit resets

*Interactive session*

- Factory agents that hit a used-up subscription limit now wait until it resets and then continue by themselves, instead of failing after about 31 minutes
- A waiting coder shows in the factory panel until when it waits, and you can cancel it meanwhile
- During a long wait a coder gives up its place, so other agents can work
- Merging never waits for a limit's reset: the commit message or changelog entry then falls back to a simpler text
- After a reboot a waiting task stays interrupted and has to be restarted by hand

<details><summary>What changed</summary>

- `packages/agent-factory/src/agents/rate-limit-wait.ts` reads the quota from genai-host's `GET /usage` and waits for the latest reset of the used-up limits that apply to the agent's model, plus up to a minute
- A wait for a known reset uses up no retry; without a readable or used-up limit the five growing retries stay
- The pi-slot is released only for waits of 10 minutes or more and only when all work is committed
- A reviewer waiting for a limit is no longer reported as silent

</details>

## feat(factory): reviewers judge if an improvement is worth its complexity

*Interactive session*

- Factory reviewers now judge whether an improvement is worth its complexity, and what is not worth it gets removed
- Coders measure improvements before and after and hand the figures to the reviewer
- Bug fixes, safeguards and functions you asked for cannot be removed for this reason
- Task previews restart their services when the performance recorder changes

<details><summary>What changed</summary>

- The reviewer receives the coder's handoff in a task's own review, and in the final review for tasks without one. It is marked as claims to check against the diff
- The general rules are in `agents/reviewer.md` and `agents/coder.md`, the factory's part in `packages/agent-factory/protocol/reviewer.md`
- `factory.yaml`: `perf/recorder.py` restarts the preview's backend, `perf/recorder.ts` its genai-host

</details>

## revert(desktop): drop the forced sRGB color profile on Windows

*Interactive session*

- The Windows app no longer forces the sRGB color profile: it did not fix the colors that look different there

<details><summary>What changed</summary>

- WebView2 starts with its usual arguments again

</details>

## feat(factory): a wave that stands still says so, and its idle time is measured

*Brainstorm plan factory-halts*

- A wave of coding tasks that stands still now says so in `waves.get` and in its card: the reason, since when, which waves wait for it and which action helps.
- You get one notice per standstill, and only after the wave's orchestrator had one turn to solve it. The blocked task no longer sends a notice of its own on top.
- `plans.get` reads `stuck`, with the wave and its reason, when nothing in a plan moves on by itself.
- `factory insights` and the factory panel (Analytics, "Details", "Standstills") show how often and how long waves stood still, per plan, week and cause.

<details><summary>What changed</summary>

- The notice key `wave:<id>:unreachable:<keys>` is replaced by `wave:<id>:standstill:<since>`.
- `standstillOf` in `wave-tasks.ts` alone decides whether a building wave stands still. It replaces `stuckKeys`.
- After the orchestrator's turn, the wave's runner rests behind a blocked task instead of looking every 10 seconds. Any new action that changes a resting task has to poke the wave.
- Insights recognise the wait for a gate proof by the wording of its stage text, so that wording in `wave-record.ts` must stay as it is.

</details>

## fix(factory): actions of read-only sessions run outside their read-only view

*Brainstorm plan factory-halts*

- Factory actions work again in a supervisor session whose workspace was already merged: you can cancel, retry, diff, add and start work from there. The session itself stays read-only.
- `tasks.cancel` answers success only once the task's final state is recorded, even when its worktree is gone. Otherwise it says why it failed.
- A cancel is remembered: if the process that asked for it dies midway, the factory completes it later. `tasks.retry` of the task takes it back.
- `waves.retry` no longer restarts a task whose cancel is still open.

<details><summary>What changed</summary>

- In a read-only view, `cli.ts`, `agent-call.ts` and `spawnDetached` run their work outside it as a service of the systemd user manager (`base/read-only-view.ts`). Without a reachable user manager the call fails with an error that names the cause.
- `factory slot` and `factory borrow` stay inside the view, because they run commands the agent chose.
- A cancel no longer starts a runner. Its request is the marker file `tasks/<id>.cancel` in the factory's home folder, completed by the task's or the wave's runner.
- `scenarios-read-only-view.test.ts` covers all six actions under a real read-only mount. It runs only when named or through the package's `scenarios` script.

</details>

## build(android): read the signing key from the environment

*Interactive session*

- Local Android builds take the signing key from your Bitwarden secrets, no key file needed

<details><summary>What changed</summary>

- Gradle decodes `ANDROID_KEYSTORE_BASE64` itself, locally and on GitHub, with the password from `ANDROID_KEYSTORE_PASSWORD`
- Without these variables the APK stays unsigned, as before

</details>

## perf(factory): read a brainstorm's texts with its first answer

*Interactive session*

- Texts in the Plans view are there right away, without a "Loading…" first
- Finished plans still load only when you open them, so the view stays much smaller than it once was (315 KB instead of 2,019 KB)

<details><summary>What changed</summary>

- `brainstorm.get` takes `foldEnded` instead of `slim` and answers all texts
- `brainstorm.details` answers plans only (version 2)
- The page no longer falls back for older factory versions: the Plans tab needs the factory release of this merge

</details>

## feat(factory): one spawn_subagent tool for every agent that takes one task and returns one report

*Brainstorm plan subagents*

- Supervisor and orchestrator agents now start helpers with one tool, `spawn_subagent`, which replaces `scout`: you name the type (`scout` or `explainer`) and the task.
- A wrong or unknown parameter is refused by name instead of being ignored.
- If the definition of the scout or explainer in `agents/` is broken, a Pi supervisor session still starts. It only lacks `spawn_subagent` and shows the error.
- Reports and records of earlier scouts stay readable.

<details><summary>What changed</summary>

- `scouts.start` takes `type`, `task`, `tier` and `params`. The old form with `concern` and `role` is refused, so scripts that call it need the new one.
- `questions`, `length`, `writes`, `wait` and `repo` now go inside `params`. An explainer no longer accepts `length` and `writes`, which never had an effect on it.
- What is special to a type stands in `packages/agent-factory/src/agents/subagents.ts`; its description, general prompt and built-in tools come from `agents/`.
- New scout records store their parameters in one column, `params`. The old columns are only read for older records.
- Orchestrators started by an older release can still call `scout`; new ones are not offered it.
- A change under `agents/` now also runs the `openapi` check, because the frontend's copy of the factory's answers contains those descriptions.

</details>

## refactor(agents): every agent is defined once, in one format and one folder

*Brainstorm plan subagents*

- Each of the factory's nine agents (scout, explainer, coder, documenter, reviewer, committer, planner, orchestrator, architect) now has one file in `agents/` at the repository's root. It holds the agent's name, a one-line description, its built-in tools and its general prompt
- Edit that file to change how an agent works. The change reaches the factory's work with the next factory release
- A mistake in one of these files stops only that agent, and the error names the file and what is wrong

<details><summary>What changed</summary>

- `packages/agent-factory/roles/` is gone. The factory's own rules for its agents are in `packages/agent-factory/protocol/`, those for coder and documenter in `src/agents/prompts.ts`
- harness-bridge has two new functions: `loadAgentFile` reads one agent file, `agentRole` makes it a role that can be run
- `agents/` is a workspace package and part of every factory release, so the factory no longer runs without that folder
- An agent's own finding categories are now set as `findingCategories` in its row of `ROLES` (`src/agents/agent-roles.ts`), instead of `categories_findings_additional` in a role file

</details>

## refactor(threads): factory agents are hidden by harness-bridge instead of an id file

*Brainstorm plan subagents*

- Factory agents stay out of Alt+A and all your other session lists, as before. The engine now keeps them hidden from the moment they start, instead of a separate list of ids in a file.
- Right after the update, new factory agents may wait until the old engine service has no turn running. Their log says why, and they then start by themselves.

<details><summary>What changed</summary>

- The factory creates every agent's session with `visibility: "hidden"` and no longer reads or writes `<agent dir>/factory/agent-threads`. A start rejected as `outdated` is tried again every 10 s until it succeeds or is cancelled.
- The backend's session sweep never adopts a hidden session. Nothing writes to `thread_factory_sessions` any more; its existing rows stay and keep earlier imports out of the lists.
- `src/lib/threads/factory_agents_migration.py` hides the sessions named in the old file, then removes the file once it has been untouched for 24 hours. The module's header says when it can be deleted and what goes with it.
- When promoting by hand, deploy the backend first, then genai-host, and the factory release last.

</details>

## feat(chat): give the plain chat the agents' plot, search and page tools

*Interactive session*

- Chats now use the same tools as agents: interactive plots, web search and reading web pages, several of them in one answer
- The model checks a draft of its plot before you see it, if it can see images; otherwise a note under the plot says so
- Diagrams and mind maps no longer need a tool: just ask for one
- Type `$latex-ocr` and attach an image to get its text and LaTeX
- The workspace agent is gone and deep research is parked; older chats still show their results

<details><summary>What changed</summary>

- Chats list and call their tools through genai-host's `POST /tools/chat`; the separate Python tool definitions are removed
- At most 12 tool calls per answer; a plot is shown after three drafts at the latest
- `show_plot` answers a version it has not drafted yet with its draft instead of a refusal
- If you had switched off plots or web search, their successors stay off
- Deep research lives in `src/lib/assistant/legacy/`, its settings are removed

</details>

## perf(browser): keep agents' browsers still and within their CPU limit

*Interactive session*

- Agents' browsers need far less CPU on pages that show running work: about 1% of a core or less instead of roughly 10-30%
- Browsers of factory reviewers now stay within their limit of 2 CPU cores
- If your system asks for reduced motion, spinners, status dots and loading placeholders stand still too

<details><summary>What changed</summary>

- Agents' browsers always start with `--force-prefers-reduced-motion`; GPU drawing stays on where available
- One rule in `globals.css` stops `animate-spin`, `animate-pulse` and `animate-shimmer` under reduced motion
- `browserScope` removes `DBUS_SESSION_BUS_ADDRESS`: with it Chrome moved itself into a group without a CPU limit

</details>

## feat(scheduled-tasks): run prompts on a schedule, with view and tools

*Interactive session*

- **Scheduled tasks**: let a prompt run by itself, once, at an interval, daily, on weekdays, weekly or by cron
- Click the clock icon in the sidebar to create, edit, pause, run or delete tasks, see their next and last runs, and open a run's session
- Each run starts a new session in a folder you choose, or continues one existing session
- Ask an agent in chat, e.g. "run the tests every weekday at 8", and it schedules the task for you
- Runs missed while the machine was off are caught up by one late run

<details><summary>What changed</summary>

- The backend's new `task_scheduler` job starts due tasks; PostgreSQL makes sure that no run starts twice
- Agents get the tools `schedule_task`, `list_scheduled_tasks` and `delete_scheduled_task`
- Runs of a task are at least 5 minutes apart, with at most 50 tasks per user and the last 50 runs kept
- Development and production keep separate tasks, and previews start none by themselves
- `scripts/dev-db-from-prod.sh` pauses all scheduled tasks in the copy, so no prompt goes out twice
- `.docs/system-overview.md` and `.docs/architecture.md` describe scheduled tasks

</details>

## feat(settings): add a theme picker with accent and surface levels

*Interactive session*

- **Theme picker** in the sidebar settings: choose one of 8 themes or your own accent color, and the whole app changes live
- Set the **lowest and highest surface level** separately for dark and light mode, and let some of the accent into the surfaces
- Text, links, code, file names and status colors adjust themselves to stay readable
- **Default** brings back the usual look, **Hold: before** shows it while you press
- Your theme syncs to all your devices, including the mobile view

<details><summary>What changed</summary>

- New per-user setting `custom_theme`, validated by the backend and applied before the first paint
- `src/frontend/lib/theme/customTheme.ts` derives all colors from one hue, an accent strength, a tint and two levels per mode
- Plots, diagrams, terminals, notebooks, PDF pages and the animated background follow the theme
- Neovim's own colors keep a minimum contrast on raised surfaces

</details>

## feat(skills): analyze-factory finds where the agent factory wastes cost

*Interactive session*

- Agents can use the new skill `analyze-factory` to find where the agent factory spends tokens, money and time, e.g. for "why did the cost per merged task rise?"
- It covers cost per role and model, context and cache, tool use, rework, orchestration, planning and waiting time, each with dated baselines and known traps

## feat(diff): choose the start of a diff and keep a queued /compact

*Interactive session*

- A `/compact` queued with `Alt+Enter` now runs even if you switch to another session before the agent is done. If it fails, you see the error when you open that session again
- The changes view lets you choose the start: **Target branch** (default) shows only this work, **Session start** also shows what was merged in since. Both include uncommitted changes
- The choice appears for factory tasks that have not landed, and for sessions opened from now on
- Factory task titles stay readable with both sidebars open, and long headings are cut to one line where intended

<details><summary>What changed</summary>

- `tasks.diff` takes `since` (`target` or `start`), and workspaces record the commit they started from
- Headings and paragraphs use `text-wrap-style`, so that `truncate` works on them

</details>

## feat(skills): add analyze-performance skill and fix the views benchmark

*Interactive session*

- Agents now have a skill for analyzing gigachad's performance: where to look for each part of the app, which command answers which question, and what is already known
- The benchmark of the plans view and task board works again

<details><summary>What changed</summary>

- `skills/analyze-performance/` with one section each for session start, conversations, search, data transfer, backend, factory and page load
- `perf/bench/factory_views.py` sends the same requests as the page. It still sent a field the factory no longer knows

</details>

## feat(harness-bridge): sessions can be hidden from the user's own

*Interactive session*

- Nothing changes for you yet: this is the groundwork for keeping helper agents out of your session list in one reliable way

<details><summary>What changed</summary>

- harness-bridge sessions have a visibility, `listed` or `hidden`, set when they are created or forked and changeable later
- Session lists can be filtered by it, also through genai-host
- An engine that is too old for it refuses the request instead of showing the session

</details>

## feat(perf): record what the user feels in the browser

*Brainstorm plan perf-next*

- The app now records how long you wait for what you do on desktop and phone: opening sessions, chats, files, diffs, plans and the task board, switching tabs, searching, and getting the first answer to a message.
- `uv run python -m perf.report --browser --instance production` shows those waits, split into page, network, backend, engine and model. It also shows stutters, slow inputs and how much traffic you caused yourself. It fills up as you use the app after the next deploy.
- `perf.report` now opens with the three longest waits. Like `perf.follow`, it leaves out previews and agents' browsers unless you ask for them with `--instance`.
- `uv run python -m perf.bench.page` clicks through the app by script and reports the same figures for desktop and phone, for example to compare two versions. It needs a test instance that records; `perf/README.md` explains how.
- Task and wave details that fail to load are now retried every 15 seconds while you keep them open.

<details><summary>What changed</summary>

- The page times its interactions in `src/frontend/lib/perf` and sends them in batches to a new backend route, which refuses a whole batch if one record is invalid.
- Requests carry `X-Trace-Id` and `X-Page`, so backend, engine and model records can be matched to a wait.
- A new stream client is counted only if it opens its connection through `lib/client/streams/transports.ts`. Terminal and Neovim sockets are not counted.
- A new picker with a server search must pass `hasSearchFailed`, and a new phone file view must pass its error to `useFilePainted`. Otherwise failed loads are recorded wrongly.
- Known gap: a first answer can occasionally lack its backend, engine and model split when another request takes the trace first. Its total time stays correct.
- Still open: `restart_on` in `factory.yaml` lacks `perf/*` for `genai_host` and `backend`, so a refreshed preview keeps running the old recorder.

</details>

## fix: resolve the conflict of master merged into perf-next

*Brainstorm plan perf-next*

- fix: resolve the conflict of master merged into perf-next

## perf(factory): plans view and task board load only what they show

*Brainstorm plan perf-next*

- The Factory panel loads far less when it opens: about 0.6 MB instead of 8 MB on this repository. It does not appear measurably faster yet, because the factory still takes most of the time to compute its answer.
- Ended plans show their tasks, time and cost at once. Their waves, points and feedback load when you open the plan, with a Retry if that fails.
- Long texts of ideas, decisions and specifications follow a moment after the panel appears. Until then they show "Loading…" and cannot be edited, so no stored text is overwritten by an empty one.
- The task board, on desktop and phone, loads about 75 % less. A task's details and a wave's reviews and merge load when you open them.
- All of this takes effect once the factory release with this change is installed; until then the app loads the whole lists as before.

<details><summary>What changed</summary>

- `brainstorm.get` takes `slim: true`, and the new read `brainstorm.details {plans?, texts?}` answers what that leaves out
- **Breaking:** `brainstorm.get` no longer takes `held`; the types `BrainstormSplitAnswer` and `BrainstormSettledPart` are gone
- `tasks.list` takes `rows: true`, and the `waveRows` part of `waves.list` also carries `createdAt`, `usage` and `endedAt`; otherwise, calls without the new params answer as before
- Previews fed with the owner's plans run the factory code of the checkout that feeds them, not the installed release

</details>

## fix(factory): show the messages of agents that run as engine threads in a task's session view

*Brainstorm plan perf-next*

- Opening a factory agent's session shows its messages, tool calls and results again, both while it runs and after it has finished.
- This now also works for agents such as reviewers and orchestrators, whose sessions could not be found before.
- A session that cannot be found or read says so in place of the conversation, and one without messages says "No messages in this session so far". Before, you saw an empty pane or endless loading.
- The phone's task screen follows the same rules, and tells you when refreshing a conversation it already shows has failed.

<details><summary>What changed</summary>

- The session route finds an agent's engine threads through the factory's launch records (`agents/*.jsonl`) and `thread.json`, then reads their session files with the existing reader. Several threads of one session follow each other, oldest first.
- The backend now reads the format of these two factory files directly, so a change to either must include the Python reader in `src/lib/factory_client/`.
- The route's paths and answer shape are unchanged, and it still needs host access.

</details>

## perf(app): views update on change instead of asking every few seconds

*Brainstorm plan perf-next*

- An open folder diff now updates when a file changes, including when you save an already changed file again. While nothing changes it asks nothing; before, it sent 30 requests and started 120 git processes per minute.
- An agent's timeline and transcript update when the agent has news, instead of being read every 2 seconds.
- Open questions from agents and the "Decided for you" list update when something changes, instead of every 10 or 30 seconds.
- The factory's release indicator reads its state again only when something relevant happened. The end of a promotion shows as soon as it is announced.
- If an agent or a promotion is killed, its open view notices after up to 45 seconds. Folder diffs of repositories with more than 5,000 folders still refresh every 2 seconds.

<details><summary>What changed</summary>

- `WS /api/factory/changes` sends `topics` with each `factory_changed` notice. A notice without `topics` means that everything may have changed, and older pages keep working.
- A new file or folder in the factory home needs an entry in `_HOME_ENTRY_TOPICS` in `factory_changes.py`. Without one, each change of it makes every view read again.
- The factory writes `thread-news/<session id>` at most once per second while an agent's thread has news. Agents started by an older release lack it, so their messages can take about 10 seconds to show.
- `WS /api/files/watch` also sends `checkout_saved` and `checkout_unwatched`; `WS /api/threads/ws` also sends `asks_changed` and `decided_changed`.
- Views follow their topics through the new hook `useFactoryNotices`, or through `topics` in `factoryViews.ts` for shared reads.

</details>

## feat(perf): one perf folder that records and explains where time goes

*Brainstorm plan perf-next*

- The app now records by itself where its time goes: requests, live connections, git, factory and model calls, searches and session starts. Recording begins with the first restart of the backend, genai-host and the Pi engine on this version
- `uv run python -m perf.report` lists the worst bottlenecks and compares them with the period before; you can narrow it by date, area, name, instance or a single action
- `uv run python -m perf.follow` shows one figure per day or week and names the commits behind a jump
- Repeatable benchmarks measure session start, search, opening a long session, the factory views and the size of the web app, e.g. `uv run python -m perf.bench.session_start`
- Time spent waiting for a model is kept apart from the app's own time. Details stay for 90 days (`perfDetailDays` in the machine settings) and at most 2 GiB, daily summaries for good

<details><summary>What changed</summary>

- New top-level folder `perf/` with the recorders for Python and Bun, the reader, the reports and the benchmarks; `perf/README.md` explains how to use them and how to read the figures
- Records lie outside the repository in the state folder `gigachad-bot/perf` (or `$GIGACHAD_PERF_DIR`), shared by production, development and previews; each machine keeps its own
- A process records only when its start script names the instance in `GIGACHAD_PERF_INSTANCE`, so tests and commands write nothing
- Every backend request has a trace id, returned as `X-Trace-Id` and passed on to genai-host and the Pi service; `perf.report --trace <id>` lists its records from all of them
- A background job of the backend compacts finished days into Parquet files in a process of its own

</details>

## perf(threads): start a session without a spare in about half the time

*Brainstorm plan perf-next*

- A new session that finds no prepared spare should be ready in roughly half the time: creating its worktree and session now takes about 1.1–1.3 s instead of 2.8–3.1 s.
- The agent starts together with the session, so a first message sent a few seconds later no longer waits for it to start.
- The first session after a restart of the agent engine starts faster.
- Pi in a terminal starts about 0.3–0.4 s faster (measured on a busy machine) where the factory extension is installed. The first scout, `/factory` task command or skill call of a session takes slightly longer instead.
- The first new session after npm packages change in the main checkout, and sessions on branches with other packages, still wait about 1 s for `npm install`.

<details><summary>What changed</summary>

- **Worktree folders:** a new clone skips `npm install` once npm has reported an identical clone as up to date (marker: `.git/pi-slot.npm-stamps.json` in the main checkout). Git checks out with 8 workers, and the `node_modules` copies are made at once.
- **Agent start:** without a spare, `spare_threads.start_thread` starts the agent process in the background. If that fails, it is only logged, and the first message starts the process as before.
- **Workspace answers:** the backend remembers the factory's answer from opening a workspace until the workspace's record or a branch tip changes. An agent that only announces itself in the record does not count as a change.
- **Engine:** it asks Pi for the model list as it starts, which runs one extra Pi for about 2 s at every engine start.
- **Factory's Pi extension:** large parts load on first use. Only `src/pi/` may import a relative path late, and only as a quoted string literal; `area-order.test.ts` checks this.

</details>

## perf(factory): stop reading whole sessions, records and headers again and again

*Brainstorm plan perf-next*

- Messages of running coders and scouts now show in the app within about 10 seconds.
- An idle factory puts less load on the machine. On a synthetic store with one running task, one wait, a notifier and an open board went from about 824,000 to 55,000 read calls per minute, and from 8.9 to 5.4 seconds of CPU. This was measured before the new `tasks.wait` was added.
- `tasks.wait` now reacts to file changes instead of checking twice a second. If a runner is killed, the wait can take up to 30 seconds to notice.
- Token and cost figures of a running agent can lag by about 10 seconds, or by up to 60 seconds after its runner was killed.

<details><summary>What changed</summary>

- Agent sessions write an empty activity marker to `<factory home>/thread-activity/<session id>`, at most every 10 seconds while there is news and again when a run ends. A running session's summary is read again only after its file, threads or marker changed, or after 60 seconds. Runners of an older release write no marker, so their sessions are read as often as before.
- Lines of the task index now hold the task's `tag`, so a tag's tasks are found without reading every record. Older lines are completed on first use, with no migration.
- The wave runner reads its log only after the wave's change marker moved, or after 45 seconds without a change.
- The backend's session sweep opens only session files whose header it does not know yet.
- `bun scripts/measure-looks.ts <factory root> 60 idle` in `packages/agent-factory` measures what an idle factory reads and computes per minute.

</details>

## test(factory): stop waiting for a tool server that is already gone

*Interactive session*

- The factory release is no longer blocked by a test cleanup that waited for a server that had already stopped

<details><summary>What changed</summary>

- The shared test helper `stopToolServer` ignores a lock file whose process no longer runs
- A regression test covers a lock left behind by a stopped tool server

</details>

## feat(preview): open the agent's page in the user's own preview

*Interactive session*

- **Open this page**: a button in the agent's browser panel opens your own preview at the page the agent is on
- Closing the preview no longer stops the app while the agent has it open; it stops after 15 idle minutes once the agent is done
- Agents finish on the page that shows their change, with sample data saved
- Factory agents can list everything below one directory of the repository map

<details><summary>What changed</summary>

- A preview closed while it is still starting stops at once
- An opened page is forgotten once the preview stops or the thread gets a new workspace
- The browser panel follows page changes that happen without an agent command
- Architect and planner start with the map's directories only

</details>

## feat(factory): no shell guard, and a test app with ready examples

*Brainstorm plan factory-lean*

- Links of the form `?open=...` can now also open an agent chat, a Markdown or LaTeX file in the workbench, a repository's uncommitted changes, or its factory board. They also work in a browser tab that already had tabs open in the app.
- Agents that only read code, such as scouts, reviewers and orchestrators, no longer have shell commands refused because of how the command is worded. They are still told not to change files, and changed files in their own folder are put back after a run.
- An agent that claims a preview app to check its work now finds ready examples: documents, a PDF, an image, a notebook, three agent chats and a small made-up factory plan. The claim answers a direct link to each.
- A claimed preview app shows that made-up plan instead of your real factory tasks. `factory/preview.sh plans <url>` still brings your real plans in.

<details><summary>What changed</summary>

- `base/read-only-bash.ts` is gone. The rules of the scouts' `git` tool moved unchanged to `base/git-rules.ts`, and `pi/thread-shell.ts` now only hands commands the agent's values.
- Without the guard, a reading agent's changes outside its own folder, to ignored files, or through branches, pushes and stashes are neither stopped nor undone.
- `factory/preview_seed.py` creates the examples and writes their links to `links.json` in the app's data folder. The app pool and the `app` tool pass them on. The tool lists them once the new factory release is installed.
- `factory/preview_sample_plan.py` adds a plan with a running, a blocked and a merged wave. It uses the existing stand-in for the `factory` command, which refuses to approve plans there.
- The seed now takes 0.47 s instead of 0.32 s (median of 7 runs).
- The description of the app `main` in `factory.yaml` does not name the new examples yet, because no task may change that file.

</details>

## perf(factory): tell orchestrators only what changed, and the user what each wave achieved

*Brainstorm plan factory-lean*

- When a wave of factory work merges, the chat of the session that supervises it now shows a summary: what changed, how to try it, relevant numbers and what is unfinished. It is readable without a click, on desktop and phone.
- The summary also covers what the final reviews reported as fixed or still open. It follows your story format if `~/.agents/prompts/story-format.md` exists.
- A wave without a usable summary still merges and shows the one-line notice as before.
- Orchestrators are no longer woken for branch updates that need no action, and they get those updates without the full diff. This should lower the cost of a wave; the saving has not been measured.

<details><summary>What changed</summary>

- **Branch updates:** one without a predicted conflict lists files, commit titles and the `git diff` command. It wakes the orchestrator only if the wave would otherwise stand still. With a predicted conflict, the diff is still included.
- **`orchestration_done` (breaking):** every decision needs a `key`. Later closings state only new or changed decisions and list dropped ones in `withdrawn`; all others still hold. Decisions stored without a key stay valid.
- **`FactoryCard.summary` (breaking):** text on a merged wave's card, still a list of sections on a plan's card.
- **Reports:** coders' handoffs have no line limit any more, and a wave's final reviewer can add a `report` to its verdict.
- **Map updates during a wave's review:** they start only once the review has merged in its sources and target, and overviews above a rewritten one are refreshed too.

</details>

## perf(factory): update the map once per wave and review approved work only once

*Brainstorm plan factory-lean*

- Coding tasks finish with fewer rounds: a coder is no longer sent back to update the repository map. Only a code file without a header comment still returns a task, and only once.
- While a wave is being reviewed, scouts update the map notes and overviews its change made stale. The review and the merge don't wait for them, and a failed update leaves those pages marked stale.
- If a wave is reviewed again after an approval, the reviewer judges only what the wave changed since then. If only other work came in, the approval carries over without a reviewer.
- The whole change is still reviewed again after a rejection, after a contract change, or when a merge conflict was resolved in a way no diff can show.
- Single tasks outside a wave get no map update, so pages they make stale stay marked until a later wave, a scout or `repo-map populate` updates them.

<details><summary>What changed</summary>

- `wave-map-update.ts` starts at most 3 scouts per update, at the tip of the wave's branch. A landing leaves them running, and cancelling the wave stops them.
- The wave's `review` event has a new optional `contracts` hash. An approval recorded without one leads to a whole review.
- `ownChangeBaseSince` finds a wave's own change since an approved commit, and `ScoutRequest.commit` lets a scout work at a named commit.
- Removed: the merge result `stale_notes`, the option `refusesStaleNotes` and the block reason `max_rounds: map`.
- Coders and documenters keep `map_write`, but no longer get the repository's instructions for file notes.

</details>

## perf(factory): cheaper orchestrators: woken only for open points, started with directories only

*Brainstorm plan factory-lean*

- Orchestrators are no longer woken when coders finish with nothing left open. A wave with a complete plan then goes straight to its review, which saves many turns that decided nothing
- A coder's handoff now ends with `Open points: none` or says what is open. A missing or unclear answer counts as open, and an unread handoff is passed on at the orchestrator's next turn
- Orchestrators start with the map's directories and summaries instead of a list of every file, which makes each of their calls cheaper. The Factory panel's Docs tab shows this map for the role Orchestrator
- Every factory agent that can run commands is told in the same sentence not to run full test suites, because the factory runs them itself

<details><summary>What changed</summary>

- `orchestration_done` has a new required parameter `plan_complete`. The wave event `orchestrated` carries it as an optional field, and a missing value reads as false
- While `plan_complete` is not true, or when tasks can never start and nothing else moves the wave, every handoff wakes the orchestrator as before. Questions, blocks, rejections, failed suites and branch syncs with a message also wake it as before
- The question for the changelog entry now includes handoffs the orchestrator has not read yet
- `goalMap` gives the index without files; the architect and the planner keep the file list through `goalMapWithFiles`
- The shared sentence is `PROMPT_NO_FULL_SUITES` in `packages/agent-factory/src/agents/prompts.ts`. The protected `.factory/agents/coder.md` still has its own wording

</details>

## perf(factory): several browser steps in one call

*Brainstorm plan factory-lean*

- Factory agents can now do several browser steps in one call, such as open, wait, take a screenshot and read the console. The steps run in order and stop at the first failure, and the answer shows each result and names the step that failed.
- Agents now see a screenshot directly in the answer, without a second call to open the file.
- Reviewers and the other agents that use the browser are told to group steps they already know, which should make UI reviews cheaper.

<details><summary>What changed</summary>

- The `browser` tool takes either `command` with `args`, as before, or a list `commands` of the same objects.
- Every command in a list is checked against the existing limits before the first one runs, so one refused command refuses the whole call.
- An aborted call starts no further command; the one already running finishes or times out.
- Screenshots come back as `images` in the tool result, and the text still names each file's path, which a failed UI check in a review verdict needs.

</details>

## feat(factory): record what proves a change helped and catch generated files early

*Brainstorm plan factory-lean*

- `factory insights --split <time or release>` compares merged waves before and after that point: time from start to merge, waiting for earlier waves, cost, orchestrator wake-ups and reviews. Waves are grouped by the models their coders ran on.
- `factory insights --wave <id>` also shows how long the wave itself took apart from its waiting, which factory release it ran on, why its orchestrator was woken and how much of the change each review covered.
- Wake-up reasons and review scopes are recorded from this release on. Older waves show them as unknown.
- A wave's task now fails at its own merge when it leaves the generated API types or the frontend's copies of the factory answers outdated, or imports an undeclared Python dependency. Before, this only showed in the full run at the end of the wave.

<details><summary>What changed</summary>

- Each orchestrator turn leaves an `orchestrator_turn` run fact with its reason, outcome, usage and whether it acted. Turns whose agent never started, or whose runner was killed, leave none.
- Review events carry an optional `scope`: `whole`, `since_approval`, `since_rejection` or `unchanged`.
- A wave's state has `mergeHold`, the time its finished work waited for earlier waves. It is computed from events already stored, so ended waves are replayed once and get the figure too.
- The insights answer has the new optional keys `measures` and `comparison`; its version stays 1.
- `factory/gates.sh` runs the new checks only at a wave task's merge, and only when a changed path can affect them.

</details>

## fix(harness-bridge): resume from a cursor before the first event

*Interactive session*

- A page that connected before a session's first event now resumes where it left off instead of loading everything again

<details><summary>What changed</summary>

- The engine's event log no longer takes "nothing was removed yet" for "the start was removed" when it resumes from a cursor of sequence 0
- The test in `packages/harness-bridge/test/pi/serviceCore.test.ts` that failed on every run passes again

</details>

## feat: open any host file, whole diffs for agents, inbox keys

*Interactive session*

- **Files:** open any file on the machine, such as agents' reports in `/tmp`. Credentials and system folders stay blocked, now including `~/.bws-token` and the Claude and Codex logins
- **Keys:** `r`, `d` and `m` in the open workspace popover start review and merge, the diff, or the merge. In an agent tab, `Ctrl+Enter` and `Alt+Enter` on an empty composer open the next and previous inbox session
- **Reading:** sending a message while you read older ones no longer scrolls or collapses cards
- **Diff:** the file header is part of its card, and closing a workspace diff on one side closes both
- **Factory:** reviewers can read the whole diff, and orchestrators, planners and architects can look up any wave or task

<details><summary>What changed</summary>

- `read_diff`, `tasks.diff` and `map_read` answer in numbered parts below 18 KB, because Pi cuts longer tool answers in the middle
- `tasks.get` takes `part` (`brief`, `messages`, `checks`, `files`), `round`, and `page` for long parts
- `tasks.diff` works for merged tasks and includes a running coder's uncommitted work
- Map views no longer pad their columns, which made long ones up to 43% smaller
- Rarely used tools removed: `help` and `tasks.list` for coders and documenters, `factory` and `scout` for reviewers, `insights` and `waves.table` for orchestrators
- Supervisors no longer see `scouts.start` and 8 `workspaces` actions listed, but can still call them

</details>

## feat(chat): add a tool route for chats with public-only page fetch

*Interactive session*

- Nothing changes for you yet: this prepares normal chats to use the same plot, web search and web page tools as agents

<details><summary>What changed</summary>

- genai-host has a route for chats, `POST /tools/chat`, that reaches only `show_plot`, `web_search` and `web_fetch`
- A chat's `web_fetch` reads public web pages only, never services of this machine or its network
- Tools of the tool server can return structured data next to their text
- For chats, `show_plot` returns the finished plot and `web_search` its sources as structured data

</details>

## perf: start sessions, search and open long threads much faster

*Interactive session*

- New sessions start in under a second when a spare one is ready: one waits in each project you used in the last 24 hours, up to a limit per machine
- The session picker (Alt+A) opens at once and shows its first preview sooner, and going back to a recent session needs no reload
- Searching all sessions is several times faster for most words
- Long sessions open with their newest messages first, and older ones load in the background
- Previews and browsers controlled by agents show a still background instead of the video

<details><summary>What changed</summary>

- Session search parses only the message lines that match, and keeps the texts of files it has read
- Unchanged factory lists are answered without their content, and a running agent's transcript sends only what is new
- The file picker shows its last list while it refreshes, and sorts faster
- Reused worktrees skip an `npm install` that would change nothing
- The port range for previews is now 8100-8299
- New tables for spare sessions: schema steps 0048 and 0049

</details>

# 2026-12-26

## docs(zettelkasten): add a user guide with examples

*Interactive session*

- The zettelkasten has a user guide with examples: writing, searching, editing and organising notes, and using them with Obsidian or Notion. It is in `.docs/zettelkasten.md`

<details><summary>What changed</summary>

- The system overview's section on the zettelkasten is shorter and links to the guide
- `AGENTS.md` lists the guide, so agents keep it current

</details>

## feat(plots): agents draw plots; save, copy and insert visuals anywhere

*Interactive session*

- Agents can draw interactive plots right in the chat, on the phone too. They look at a draft first and improve it before you see it
- Plots, diagrams and mind maps have Copy and Save buttons
- Saved ones can be inserted into canvases, Markdown documents, zettelkasten notes and LaTeX, there as sharp PDFs
- Zettelkasten notes show images
- Fix in the Findings panel sends just the finding numbers, and the agent closes the findings when it is done

<details><summary>What changed</summary>

- New tool `show_plot` on gigachad's tool server, with drafts drawn in Chrome through choreographer
- Plot scripts no longer fail over a missing print line, and Plotly's errors reach the agent shortened to what matters
- Plots use the app's own tones instead of hard black and white
- Mind maps show formulas at once and no longer load KaTeX from the internet
- Web links in Markdown files and notebook output open in a new tab, links that lead nowhere show as blocked
- Factory decisions may have several lines, and a wave stops with the error as its reason when a turn fails the same way twice
- `factory/gates.sh --reuse` shows git's own error and goes on without reuse
- Live previews run on their worktree's own Python packages

</details>

## fix(desktop): show plain sRGB colors on Windows like on Linux

*Interactive session*

- The Windows app shows colors as plain sRGB, like the Linux app, instead of converting them to the monitor's color profile. This should remove the yellow, warm tint some monitors get.

<details><summary>What changed</summary>

- The Windows webview starts with `--force-color-profile=srgb`, in normal and dev mode. Linux and Android ignore it.
- Not yet confirmed on a Windows machine.

</details>

## ci(desktop): unpack the Tauri CLI on Windows without unzip

*Interactive session*

- The Windows build of the app no longer stops at its first step on GitHub. A Windows installer appears on the release page once a build passes all steps.

<details><summary>What changed</summary>

- `.github/actions/app-toolchain/action.yml` unpacks the Tauri CLI on Windows with the system's own `tar.exe`, because the GitHub runner has no `unzip`

</details>

## feat(factory): coders ask and get answers through message pools

*Brainstorm plan factory-message-pools*

- What you write to a factory coder now also reaches the agent coordinating its wave, which reads it at its next turn. You answer coders in the app as before.
- A coder's question still pauses its task until it is answered, and a message to a resting task starts it again. A message to a task that has not started waits for it, and an old message no longer restarts a task you cancelled.
- A coder's risks and requests for contract changes are no longer added to the plan's open points. They go to its wave's coordinating agent, or to the supervisor if there is none.
- While you work a factory task in your own Pi, or it waits there for your answer, the app cannot cancel or retry it. Use `/factory cancel` in that Pi, or close it.
- If a task went on elsewhere since you opened it in your own Pi, that Pi asks you to open the session again.

<details><summary>What changed</summary>

- Each coder shares one message pool with its wave's orchestrator, or with the supervisor for a task without one. Messages stored by an older release are taken over once.
- New coder and documenter threads get `factory_message` instead of `factory_ask_supervisor` and `factory_note`. Existing threads can keep using the old tools, except in a coder's own Pi session.
- A handover through `factory_note` now goes to the coder's orchestrator or supervisor, not to the other task.
- `tasks.message` no longer writes `message` events, or `update` events with a `message`, to the wave's log. `orchestrator_launch` events no longer carry a `{task, question}` turn.
- `tasks.cancel` answers `busy` while a user's own Pi holds the task. `tasks.retry` does so while the task runs or merges there, and is refused while it waits for an answer.
- Known cost: `list`, `send` and `ask` of a supervisor read the session log of each of its tasks outside a wave, so they slow down as those tasks add up.

</details>

## feat(factory): orchestrators, supervisors and the planner message through pools

*Brainstorm plan factory-message-pools*

- Orchestrators of linked waves now settle interfaces and timing with each other directly, so fewer questions should reach the supervisor. You can see it in an orchestrator's session as `factory_message` calls.
- You still answer an orchestrator's question from its card in the app, and your message still starts its turn at once. A message that a supervisor session sends unasked now waits for the orchestrator's next turn.
- Messages to a supervisor reach whichever session supervises the plan now. If that is a Pi in a closed terminal, they wait until it is opened again.
- The planner takes part too, but reads its messages only at its next run.
- During the deploy, new supervisor sessions cannot start until the factory's new release is promoted. If that promotion fails, repeat it with `bun run promote`.

<details><summary>What changed</summary>

- The factory's tool server holds one message store, built on the message pools of `harness-bridge`. Their guarantees are described in `packages/harness-bridge/.docs/message-pools.md`.
- Removed: the actions `messages.send` and `messages.list`. `ask_supervisor` is granted to no new thread, but keeps working in threads that already have it.
- New: the action `notices.delivered`, and the wave log event `answered`, which processes of an older release cannot read.
- `waves.message` no longer writes a `message` event to the wave log. From a supervisor session it starts a turn only when it answers an open question.
- An architect can no longer write to another plan's supervisor or to the planner.
- `notify/older-plan-messages.ts` and `wave/older-messages.ts` exist only for the switch from the older release. Each says in its header when it can be deleted.

</details>

## feat(desktop): build the app for Linux, Windows and Android

*Interactive session*

- The GigaChad app now comes for Windows and Android as well as Linux, all from the release `desktop-latest`
- The Linux app no longer crashes once a server address is stored
- Installed apps update themselves: Linux and Windows at launch, Android after you leave the app
- On Android the app opens the phone interface and asks for the server address at first start
- On Windows and Android the app says so when a server address cannot work because it is not https

<details><summary>What changed</summary>

- GitHub builds Linux, Windows and Android side by side, and each publishes on its own
- App builds reuse caches for the frontend export, Rust and the AppImage
- The AppImage bundles a fixed list of GStreamer plugins
- The backend also trusts the origin `https://tauri.localhost`, which Windows and Android use
- Android releases are signed with their own key, stored as GitHub secrets
- Signing keys reach only the build steps that sign

</details>

## test(frontend): end races in findings panel and phone chat tests

*Interactive session*

- Merges are no longer held up by two frontend test files that failed now and then without a real problem

<details><summary>What changed</summary>

- The findings panel test loads the markdown renderer first, so it no longer catches the plain text shown before it
- The phone chat tests' fake chat server always receives Stop. Before, a memory cleanup at the wrong moment could leave a reply open and fail 15 tests at once
- The first phone chat test waits until the chat has loaded

</details>

## feat(access): admit only approved logins and fix guest reconnect loop

*Interactive session*

- Only approved people can use gigachad: you through your host access, others when their login is in `GIGACHAD_ALLOWED_LOGINS`. Everyone else is refused and gets no account
- Users without host access no longer see a permanent "Reconnecting", also when they open the page during a restart
- The session list no longer misses a change made while the page is still connecting
- The repository map opens inside the app, its separate address (port 8448) is gone. Its desktop app needs an SSH tunnel now

<details><summary>What changed</summary>

- `GIGACHAD_ALLOWED_LOGINS` is a comma-separated list in each host's environment file. Unset, only logins with host access get in. Restart the backend after a change
- The page opens the live connection for agent chats only once the loaded config grants host access, and reads the session lists again when it opens. The phone pages load that config themselves and repeat a failed or hung read
- New tests: a user without host access can chat, an unapproved login is refused on every route that needs a login and on every socket, and one user cannot read, change or delete another's chats, projects and documents
- Two known bugs are recorded as expected failures: sending without a chosen model, and a retired model that is still selectable

</details>

## feat(chat): show factory notices as quiet, readable rows

*Interactive session*

- Factory notices in the chat take one quiet line each instead of a block of raw text
- Several notices in a row fold into one line that names the one needing attention
- Opening a notice shows its status, progress, cost and reason, then the message as formatted text
- Older chats get the new look too
- On the phone, long one-line notices are cut at the screen's edge instead of running past it

<details><summary>What changed</summary>

- `src/frontend/lib/domain/factoryNotices.ts` parses the notices' plain text in the frontend; the harness-bridge contract is unchanged
- Titles that only inform are listed there; any other title counts as needing attention
- The closing line with commands for the agent (`next`, `details`) is no longer shown
- The phone's transcript uses the same notice text and layout

</details>

## fix(factory): refuse to revert a single task of a merged wave

*Factory task*

- Deleting a merged task that belongs to a wave is now refused, so its code stays on the target branch. To take the code out, start a new task.
- Merged tasks without a wave are still deleted together with their code.

## docs(changelog): add the entry of the merge that introduced the file

*Interactive session*

- `CHANGELOG.md` also lists the merge that introduced it, so it matches the log behind the changelog icon

## feat(factory): commit CHANGELOG.md with every merge into master

*Interactive session*

- `CHANGELOG.md` now holds every logged merge since December 23, 2026, grouped by day with the newest first
- From now on each merge into `master` adds its own entry to the file

<details><summary>What changed</summary>

- `changelog: true` in `factory.yaml`
- The file was built from the log behind the changelog icon, plus three small commits the log lacked
- A changed `CHANGELOG.md` runs no checks, like the other documents

</details>

## feat(chat): smooth zoomable diagrams and a diagram prompt for agents

*Interactive session*

- Diagrams and mind maps in chats zoom and move as smoothly as the drawing canvas, and never get wider than the message
- The wheel keeps scrolling the chat until you click into a diagram. Escape or a click outside gives it back, a double click shows the whole diagram
- Small diagrams keep their natural size, large ones start fully visible, also in canvases and opened files
- Agents in gigachad know that you see diagrams, and draw one when it explains more than text
- Mind maps use the app's font

<details><summary>What changed</summary>

- One frame for both kinds of diagram: `components/diagram/PictureFrame.tsx`
- The drawing canvas and the diagrams share their gestures: `hooks/useCameraGestures.ts`
- The agents' prompt is `templates/thread/diagrams.md`, included by `roles/thread.role.md`

</details>

## fix(factory): no lost handoffs, no overwritten contracts, clearer answers

*Brainstorm plan findings-factory*

- A command that waits for processor cores says so at once and names what it waits for. Try `factory slot -- <command>` while a full check runs.
- `factory slot --help` answers at once instead of waiting.
- A message to a task that has not started is confirmed in one line instead of the whole wave listing.
- Missing packages in a worktree are installed by factory/gates.sh or reported as a broken environment with the repair command. In the main checkout they are only reported.

## docs(factory): architecture overview and a document per large feature

*Factory task*

## docs(factory): explain how planning with the wave graph works

*Brainstorm plan stacked-plans*

- How planning works is explained in one document, packages/agent-factory/.docs/planning.md, with a diagram and an example of two linked plans.

## refactor(factory): directories central-worktree and wave-graph

*Brainstorm plan stacked-plans*

- refactor(factory): name the directory of central branches central-worktree
- refactor(factory): keep the rules of links between goals in wave-graph
- fix: the minor findings of wave stacked-plans/specification-255

## feat(factory): the architect links across plans, an optional planner cuts links

*Brainstorm plan stacked-plans*

- You or a supervisor can have the links between open plans checked and reduced: ask a supervisor chat for the planner, or run `factory planner.start`. `factory planner.get` shows the latest run. Approved plans never wait for it.
- The architect of a plan now also links the plan's goals to waves of other open plans, by what the code really needs. Changing the same files in different places is no longer a reason to wait.
- Supervisors of plans the planner changed get one message with what changed and why, and can object or change it back.
- The chat that started the planner is told how the run ended, including goals that contradict each other and are yours to decide.

## feat(factory): read and change the graph of waves in one step

*Brainstorm plan stacked-plans*

- A supervisor can show the whole graph of a repository's open plans at once. To try it, ask a supervisor session for `graph.get`.
- A supervisor can rearrange links and move goals that have not started to another plan in one step with reasons, and no notice of a cancelled wave appears. To try it, ask it to move a queued goal to another approved plan.

## feat(factory): waves link to waves of any plan

*Brainstorm plan stacked-plans*

- An approved plan starts at once. A wave that needs a wave of another plan starts when that one is built, and the plan graph names the wave and plan it waits for.
- Links between plans can no longer be edited in the plan graph. Links are set on specifications, to specifications of any plan, can be changed until the plan has landed, and take effect with the change.
- Cancelling a wave no longer cancels the waves that build on it. They keep their work and wait, and their supervisor is told. The same holds when the specification they link to is deleted.
- A plan lands on the branch it was approved from. In a gigachad session that is the branch the session lands on.

## feat(factory): waves sync early and merge without false conflicts

*Brainstorm plan stacked-plans*

- The history of a target shows a wave or plan as one merge commit instead of one squashed commit. `git log --first-parent` shows one entry per wave; plain `git log` also lists the tasks' commits.
- A wave starts as soon as the waves it comes after are built, and merges only once they have merged.
- A conflict shows up as a task of the wave, or as a fix wave of the plan, as soon as a sync meets it instead of at the landing. Such fix waves do not use up the plan's limit of fix waves.
- A wave or plan that changes no file still leaves a merge commit on its target.

## feat(factory): supervisors, architects and the planner message each other by plan

*Brainstorm plan stacked-plans*

- Supervisors can agree directly: in a supervisor session, ask it to message the supervisor of another plan by the plan's name. The other session gets it as a factory notice and starts a turn, also when it is closed.

## feat(zettelkasten): search notes by regex and edit their files directly

*Interactive session*

- Agents find zettelkasten notes with regex search: `#raft /databases` for tag and folder, `#raft|/databases` for either. The search field in the app takes the same syntax.
- Agents change an existing note directly in its file, so a small edit no longer rewrites the whole note. Notes they edit are marked unread by themselves.
- The notice that a session reads the main checkout no longer sits in your message: it is one thin row, shown once instead of with every message. Notices about a new worktree and conflicts look the same.

<details><summary>What changed</summary>

- `zettelkasten_search` answers `$ZK_ROOT/<folder>/<note>.md` paths; `zettelkasten_read` is gone
- `ZK_ROOT` replaces `GIGACHAD_ZETTELKASTEN_DIR`; its default is set by `export_zk_root` in `deploy/lib.sh`, an environment file may name another folder
- New Pi extension `genai-host/extensions/zettelkasten.ts` resolves `$ZK_ROOT` for the file tools
- Workspace notices are injected context (`engine.add_context`); new column `thread_workspaces.told_reading`

</details>

## feat(ui): raise floating surfaces and flag unmerged workspaces

*Interactive session*

- Floating windows and dialogs now use the same surface level as the rest of the app, in the Store, usage dashboard, Memory window, project dashboard and confirmation dialogs too.
- The Store detail pane and the usage dashboard blocks are set apart as inset tiles, with more readable faint text.
- The composer no longer shows the "Worktree" label. "Read-only" still appears.
- The branch icon is yellow for uncommitted or unmerged work, also for parked and merged workspaces, and its popover says which.

## chore(factory): run mini on Haiku and add the cheap tier on DeepSeek

*Interactive session*

- Small factory tasks and scouts on the `mini` tier now run on Claude Haiku 5.5 instead of DeepSeek
- Sorting zettelkasten notes and all model calls in previews stay on DeepSeek, now set as the `cheap` tier in `factory.yaml`

## feat(sessions): ask before archiving or deleting unmerged work

*Interactive session*

- Archiving a session with unmerged changes now asks first, so work no longer slips out of view unnoticed
- Deleting such a session asks too, and says that it cannot be restored
- The changes stay on the session's branch either way; sessions without unmerged work are archived and deleted as before

<details><summary>What changed</summary>

- One shared question for the inbox, session picker, document chat and sidebar; the phone asks in its own sheet
- The check reads the unmerged work freshly, waits 3 seconds at most and never blocks the action when it fails

</details>

## feat(zettelkasten): let agents write notes to browse, link and edit

*Interactive session*

- **Zettelkasten**: say "write a note about X to my zk" in a coding thread. The note is written in the background, and a link to it appears in the chat
- **Read and organise notes** with the books icon at the top left of the sidebar: folders, search by words or `#tag`, unread dots, links between notes, a graph, and editing of a note with its YAML header
- **New notes sort themselves**: a cheap model picks the folder and tags
- **No more diffs in the chat**: when new changes are merged into a thread's branch or conflict with it, you see one line you can expand, on the phone too
- **Open a thread's preview** with the eye icon in the message box

<details><summary>What changed</summary>

- Notes are Markdown files in `~/zettelkasten`, readable in Obsidian and Neovim
- New tools `zettelkasten_search`, `zettelkasten_read` and `zettelkasten_write`, only for coding threads started in gigachad
- A note lost to a restart of gigachad is reported at the next start
- New factory tier `cheap`, by default `mistral/deepseek-v4-1-flash-1017`. It is not set in `factory.yaml` yet, and no factory agent uses it
- `rfm` is understood as short for review, fix & merge

</details>

## feat(inbox): keep sessions with unmerged work under Recent

*Interactive session*

- Sessions with unmerged work stay under "Recent" until the work is merged or you archive them, also after their worktree was released
- This includes edits made while a merge was running, which the merge left on the branch
- A small branch icon marks these sessions in the inbox
- A supervisor whose waves run and merge at once now changes colour on every pulse: one blue, one yellow

<details><summary>What changed</summary>

- New route `GET /api/threads/unmerged`: the threads whose workspace holds uncommitted files or work its target branch lacks
- Work that landed as one squashed commit counts as merged; a conflict with the target or a git failure counts as unmerged
- A branch renamed through the factory is stored for its session when the workspace is read
- The inbox reads the unmerged sessions every 30 seconds while the page is visible

</details>

## refactor: gigachad's intercom is a message pool of all sessions

*Brainstorm plan message-pools*

- Messages between sessions through the intercom survive a restart of genai-host. To try it: let one agent thread send another a message; the second wakes with the whole text and the sender.
- A terminal Pi confirms the intercom messages it received; until then they stay stored and are offered again. Reload running terminal Pis once after the update, or they get no intercom messages.
- A message to a session that was deleted before it arrived goes back to its sender, who is told that it never arrived.

## feat: message pools in harness-bridge let agents talk to each other

*Brainstorm plan message-pools*

- feat(harness-bridge): define the types of message pools
- feat(harness-bridge): an injected context with a key is given exactly once
- feat(harness-bridge): keep the messages of message pools on disk
- feat(harness-bridge): sessions the engine does not run receive and confirm pool messages
- feat(harness-bridge): deliver pool messages once and return those that cannot arrive
- feat(harness-bridge): agents list, message, ask and answer through one pool tool
- feat(harness-bridge): message pools let agents of any harness talk to each other

## fix(tests): the factory release finds the test run folder helper

*Factory task*

## fix(workbench): closing a document takes its top bar controls along

*Interactive session*

- Closing a workbench document's window now also removes its controls from the top bar
- Click the file in the sidebar to bring the document back, including text you had not saved in Neovim
- A document closed with `:q` comes back with a working editor

<details><summary>What changed</summary>

- A closed document stays mounted in its tab; opening its file, or another file of the same LaTeX project, returns it to the tab
- `:q` starts a fresh Neovim session behind the closed window
- The separate "Show document" button is gone

</details>

## feat(ui): pulse the branch icon while a review or merge runs

*Interactive session*

- The branch icon next to the message field pulses yellow while a review or merge runs or is scheduled. It stays a steady yellow when the worktree only has uncommitted changes, and red after a conflict or failed merge.

## fix(tests): test runs leave nothing behind in /tmp

*Factory task*

## feat(ui): live supervisor status and sidebar that follows disk changes

*Interactive session*

- A supervisor session shows as running in the inbox while its factory waves work, even when the session itself is idle.
- Its dot pulses yellow while a wave is reviewed or merged, and changes gradually between blue and yellow when waves run and merge at once.
- The sidebar's changed files follow edits, new and deleted files, commits and branch switches by themselves, usually within a second.

<details><summary>What changed</summary>

- The rows of the factory's wave list name the session that declared the wave (`origin`).
- The backend watches the folders of the shown git checkouts that git does not ignore, and only while the page is visible. It tries again after a failure, rests between looks and leaves out checkouts with more than 5,000 folders.
- A change in one checkout reads only that checkout's git status and worktrees again.
- The end-to-end scenarios of the agent factory share Pi's compiled plugin files and start fewer programs, which makes them cheaper for releases.
- The test for hung check runs no longer fails now and then under load.
- Eight repeated test cases of the check script were removed. One runner now covers what is the same for all three.

</details>

## feat(previews): fill test apps and give previews their own engine and C4

*Interactive session*

- Agents that check gigachad's interface now get an app that already holds a small repository, a document and a chat
- Chats that agents start in such a test app no longer appear among yours and are deleted with it
- Architecture diagrams in a preview use the previewed code instead of the main checkout's

<details><summary>What changed</summary>

- `factory.yaml`: previews start their own C4 service and, except live previews of worktrees, their own Pi engine (`GIGACHAD_ENGINE_DIR`)
- `factory.yaml`: claiming the app `main` runs `factory/preview_seed.py`

</details>

## fix(previews): agents can carry out UI checks in a claimed app

*Brainstorm plan findings-ui-checks*

- Once the factory.yaml lines are in, agent sessions started for UI checks in a claimed app no longer appear in your session lists and are gone after the release. Sessions already left there are not removed.

## feat(store): browse and install agents, skills and connectors from trusted sources

*Brainstorm plan agent-library*

- Settings > Store now has the tabs Agents, Skills, Connectors and Pi packages. Search, pick an entry to see what it contains and where it comes from, then install, update or remove it.
- An installed agent can be chosen in the message box of a new thread in a folder.
- Connectors start with a hand-picked list of 25 servers that vendors run themselves, such as Notion, Linear and GitHub. Others can be added by their address, or found with the filter MCP registry, which is marked as not curated. An installed connector can be signed in to right there.

## feat(harness-bridge): MCP connectors by name, with sign-in

*Brainstorm plan agent-library*

- Where an agent reports a connector that is not signed in, you can sign in right there: in the agent picker of a new session, in the popover of a running thread's agent label, and on the phone in the agent choice of a new session and in a session's menu
- Agents can use the connectors they name. To try it, sign in to an installed connector and start a thread with an agent that names it; the agent finds the connector's tools by searching for them

## feat(composer): choose the agent of a new thread

*Brainstorm plan agent-library*

- The composer of a new thread shows the pickers in the order agent, project, branch, host. To try it, open a new tab and pick a project; on the phone, open the new-session screen.
- The agent picker lists `Coding` and your agents with name and description. Your own agents are files in ~/.os/chezmoi/dot_agents/agents/. That folder did not exist when the wave was planned, so until you add one only `Coding` is offered.
- Every coding thread names its agent: on the desktop in the composer's row, on the phone in the session menu. A chosen agent also shows what does not work for it at the moment. The chat beside a document names none.

## feat(login): one general sign-in for everything that needs a login

*Brainstorm plan agent-library*

- Model picker, Manage models, From Pi: shows which model providers are signed in, also those without models for chats. Open a provider to sign in again or sign out, or use 'Sign in to a provider' to find a further one. It works with a key, the browser or a device code, also from another machine's browser.
- Sidebar, usage section, Anthropic, 'Add account': opens the same sign-in dialog, with a link to open or copy and a field for the code. Listing, switching and removing accounts work as before.

## feat(harness-bridge): install agents, plugin bundles and skills from outside formats

*Brainstorm plan agent-library*

- Once the wave is merged, installed Claude agents and plugin bundles are offered as agents, with the fields of agents, commands and bundles that have no effect named. Installing them from the interface comes with the store.

## feat(harness-bridge): one general agent definition with optional layers

*Brainstorm plan agent-library*

- You can define your own agent: put a Markdown file with name, description and optional prompts, tools and skills into ~/.os/chezmoi/dot_agents/agents/. An edit reaches running threads with their next turn.
- A thread can be started with such an agent only through the API for now (POST /api/threads with `agent`, for example `own:reviewer`). The picker in the composer comes with specification-235.

## feat(settings): one store window, with Pi packages as its first tab

*Brainstorm plan agent-library*

- Settings now has a row `Store` instead of `Pi packages`. It opens the new store window, which shows Pi packages with everything the old window did. To try it: open Settings, then Store.

## feat(previews): run every preview model request on the mini tier

*Interactive session*

- Previews always answer with DeepSeek V4.1 Flash, whatever model is picked in the page, so trying things out no longer uses up your Claude limit
- Older chats switch to it with their next message in a preview
- Your normal gigachad keeps all its models

<details><summary>What changed</summary>

- The mini tier in `factory.yaml` is `mistral/deepseek-v4-1-flash-1017`; previews take their model from it, so it is defined once
- Scouts on the mini tier run on DeepSeek too
- genai-host moves a thread made before the pin to the pinned model before its process starts

</details>

## feat(ui): show uncommitted worktree changes in yellow

*Interactive session*

- The worktree icon in the composer turns yellow while the worktree holds uncommitted changes. Red for conflicts and failed merges still comes first
- Its popover also says "Uncommitted changes in the worktree"

<details><summary>What changed</summary>

- The backend reads `git status` each time the page asks for a thread's workspace and answers `has_uncommitted_changes`; ignored files do not count

</details>

## test: end terminal sockets cleanly and reserve preview test ports

*Interactive session*

- Two groups of tests no longer fail at random, so fewer checks have to be repeated

<details><summary>What changed</summary>

- The terminal test ends its connection cleanly before it leaves: 0 of 800 repeats failed, 57 of 800 before
- The preview tests take their ports from a range the system does not hand to other programs, through one shared helper

</details>

## perf(tests): run the frontend first and share workers in full runs

*Interactive session*

- Complete test runs use about 15 % less CPU and finish about 10 % sooner
- A test run that hangs no longer blocks all other runs: it is stopped after 30 minutes, frees its cores and says which suite hung
- One flaky wave test is fixed

<details><summary>What changed</summary>

- In a complete run the Python tests and the packages start after the frontend, and the suites share the booked cores as workers instead of each starting that many. Small checks are unchanged
- Measured with complete runs in turn: about 1,200 to 1,010 CPU seconds, 123 to 109 s
- `factory/gates.sh` ends steps that take longer than 30 minutes as a broken environment (exit 75), without counting the wait for cores, and keeps their logs
- `actions-waves.test.ts` sends its message while the receiving process is still alive

</details>

## feat(diff): ask and comment on diffs and plans, files in the sidebar

*Interactive session*

- Select code in a factory task's changes to ask about it or comment on it: an agent answers at the passage, comments go to the task's coder
- Ask and Comment also work on plans, specifications and ideas in the Factory panel beside a chat
- While a diff is open, the left sidebar shows its changed files, with a filter and the number of changed lines. Your navigation comes back when you leave the diff
- Chats can report friction as a finding

<details><summary>What changed</summary>

- `SidebarTakeover` lets a view fill the app's sidebar for a while, the navigation returns afterwards
- `POST /api/factory/tasks/{id}/questions` starts a hidden read-only agent in the task's folder
- `PassageActions` replaces `SelectionBubble`, selections grow to whole words
- A chat's answers mark only comments made on a reply
- `categories_findings` in `factory.yaml` lists the categories of findings

</details>

## feat(threads): load whole threads in the background after opening

*Interactive session*

- Threads still open with their newest part, then the rest loads in the background, so you can scroll through the whole thread without waiting
- On the phone, older messages appear by themselves as you scroll up
- Thread updates are no longer lost when a connection falls far behind, for example after a long disconnect from a busy thread
- Notices about changes merged into an agent's work show as one line instead of a full diff in the chat; click it for the details

<details><summary>What changed</summary>

- The rest of a thread is read in one request a second after opening, and only while the thread is shown and the app is visible. This replaces the read-ahead of single pages
- The longest threads transfer about 3 MB more after they are on screen, usual threads about 0.3 MB
- genai-host waits for a slow websocket to drain instead of letting messages drop past 16 MiB
- The chat has its own display for `factory-sync` messages

</details>

## fix: resolve the conflict of master merged into monorepo-restructuring

*Brainstorm plan monorepo-restructuring*

- fix: resolve the conflict of master merged into monorepo-restructuring
- fix: the open minor findings of plan monorepo-restructuring

## refactor: split the Python code into packages with their own tests

*Brainstorm plan monorepo-restructuring*

- PDF extraction and deep research run in an environment of their own. After landing, restart the development stack once, which installs it in the background, or run `uv sync --locked --project src/heavy_jobs` in the main checkout. Production deploys install it themselves. A failed installation is reported and does not stop the deploy.
- While that environment is missing or outdated, deep research and a PDF sent with a chat message show an error that names the install command. The open PDF view shows a short error in its toolbar; hover over it, or ask about selected text, to see the command. After installing, the next attempt works without a restart.
- A failed deep research run shows the last line of its error in the chat, for example `RuntimeError: no model answered`.

## refactor: bring the frontend into the shared workspace

*Brainstorm plan monorepo-restructuring*

- build(c4): the diagram service joins the Bun workspace
- chore(frontend): try src/frontend as a member of the Bun workspace
- refactor(factory): the factory's desktop screens live in one folder
- docs: say why the frontend stays outside the Bun workspace

## refactor: define the package boundaries and check them automatically

*Brainstorm plan monorepo-restructuring*

- refactor(threads): store a workspace's waiting merges in one module of their own
- feat(gates): judge imports by a list of packages with public interfaces
- refactor(threads): reach genai-host from the engine client through a public function
- refactor(workbench): turn the workbench and prompts folders of src/lib into plain modules
- build(python): give src/lib a list of packages with public interfaces and allowed imports

## perf(tests): cut waits and needless processes from the slow test suites

*Interactive session*

- Complete test runs finish sooner: about 115 s instead of 136 s, together with the earlier frontend change
- A wave test that often failed for no reason (`release-starts`) is stable
- No protection was removed: the slow tests lost waiting time and needless processes, not checks

<details><summary>What changed</summary>

- The largest Python test file is split in two, so both halves run at the same time
- Python files are compiled once per fresh checkout instead of once per worker
- memory-store's test files share three workers
- agent-factory tests wait for events instead of fixed pauses, and run some helper programs in the test process
- The check whether a preview still runs no longer scans every process of the machine first

</details>

## feat: chats report findings, and the Findings panel shows the important ones first

*Brainstorm plan report-finding*

- The Findings panel shows critical findings first, then high ones, each with its explanation. Medium ones and those the explainer closed are folded behind one line with their number. Open the Findings panel of any agent session to see it.
- Findings can be fixed or dismissed one by one, as a group or all at once. Fix writes them into the chat's message box and sends nothing by itself. A dismissal can be undone.
- The Clean up button has an agent check all open findings of the repository. Findings the explainer closed are listed with their reason and can be reopened.
- The panel's numbers per category highlight a category when more than half of its reported findings were dismissed or turned out not to be real.
- Coding chats can report findings themselves with the tool report_finding, in the categories the repository sets in factory.yaml. A new report also starts the explainer.

## feat: an explainer turns critical and high findings into a readable problem with solutions

*Brainstorm plan report-finding*

- Critical and high findings that agents report get a plain explanation with solutions and a recommendation by themselves. Findings that are not real, or not worth their complexity, are closed with a reason.
- The tier of the explainer can be set in factory.yaml under settings.roles.explainer. The default is big.
- Findings the explainer closed stay in the log with their reason and can be reopened with `memory-store exploration reopen <exploration> <finding id>`. The explainer never closes a reopened one again.
- A clean-up over all open findings can be started with the factory action explainers.cleanUp, which takes the repository's folder as `repo`. The button for it comes with specification-251.
- `repo-map populate --explore` has its findings checked and explained by explainers instead of judges. `--only explain` runs that step alone.

## feat: report_finding replaces feedback as the one tool for what an agent notices

*Brainstorm plan report-finding*

- Factory agents now report what they notice as findings with evidence. The Findings panel of the chat a plan came from shows them in the exploration named reported.
- The old feedback records can be imported as findings of category friction and impact medium: in packages/agent-factory, bun scripts/import-feedback.ts, with --dry-run to only see the numbers. It is tried on a copy first, whose folder MEMORY_STORE_ROOT names; the supervisor then runs it on the live data. Running it again imports only new records.
- A repository can set its own categories with the key categories_findings in factory.yaml, read from its default branch. Without it, security, data-loss, performance and, for factory agents, friction hold.

## perf(threads): read older pages ahead and pace the live browser

*Interactive session*

- Scrolling back through a long agent thread is quick again: the next older messages load while you scroll up
- Watching an agent's live browser uses 50 to 75% less data on a fast connection; when you take control it runs at full speed
- The live browser picture pauses while its window is hidden and shows the current page when you return

<details><summary>What changed</summary>

- `liveThread.readAhead` holds at most one older transcript page and starts only when the reader scrolls up
- The live browser asks for at most 15 frames per second unless you hold control, and withholds its frame ack while the page is hidden
- New client message `gigachad.resume` on the browser stream: genai-host lets a quiet stream go on when its viewer returns
- Measured on a 12,981-item thread on the phone view: 73 ms per step back instead of 687 ms

</details>

## fix: repair the full gates after 6352462a

*Factory task*

## test(frontend): share test workers between files

*Interactive session*

- The frontend tests need about 70% less CPU and finish in less than half the time: about 104 instead of 367 CPU-seconds and 18 instead of 50 seconds with 8 workers
- All tests are still there, and each test file still starts with fresh app code, its own mocks and a clean page

<details><summary>What changed</summary>

- Test files share worker processes, so jsdom, React and other libraries are loaded once per worker instead of once per file
- `src/frontend/vitest.runner.ts` undoes what a test file changes on globals, browser classes, listeners, timers and the page
- A test file that changes a global for good, or whose clean-up fails, now fails by name
- `vitest --isolate` still runs each file in its own worker, to check whether sharing causes a failure

</details>

## fix: miss no thread event, keep the thread list current and snapshot nested repositories

*Brainstorm plan judged-leftovers-core*

- finding-231: opening a session while its agent works shows every event. To try it, open a running session from the list and compare it with the same session after a page reload.
- finding-471: after the engine connection was lost, for example by a redeploy while agents run, sessions that finished meanwhile no longer stay shown as running. The list updates without a reload.
- finding-572: an agent can claim the running app for a worktree that contains another git repository. The nested repository is left out of the app's files.

## fix: resolve the conflict of master merged into one-owner-core

*Brainstorm plan one-owner-core*

- fix: resolve the conflict of master merged into one-owner-core

## refactor(services): one owner for each duplicated or mixed concern in backend, services and memory-store

*Brainstorm plan one-owner-core*

- No visible change is intended in the app. Loading the code that connects to the Pi engine takes about 9 ms instead of 31 ms; how much faster a whole factory command gets was not measured

## refactor(factory): one owner for each duplicated or mixed concern in the factory

*Brainstorm plan one-owner-core*

- refactor(agent-factory): start and record every agent thread in one module
- refactor(agent-factory): have the wave and architect runners call typed functions
- refactor(agent-factory): declare the keys of factory.yaml in one table
- refactor(agent-factory): move the insights card to the statistics
- refactor(agent-factory): build a coder's map context in one place
- refactor(agent-factory): answer a wave's unreachable tasks once
- refactor(agent-factory): decide a workspace's actions and view in one place
- refactor(agent-factory): name the release of a path in one place
- refactor(agent-factory): name the values handed to agents in one table
- test(agent-factory): split the shared test kit by what it depends on
- fix(agent-factory): keep the guidance in a workspace card's next row
- fix: findings of the wave's review round 1

## perf(gates): skip suites that already passed on the same inputs

*Interactive session*

- Full test runs skip suites that already passed on exactly the same files, so waves and merges repeat less work. In a replay of 372 past runs this saved about 20% of their CPU.

<details><summary>What changed</summary>

- `merge_gates` runs `factory/gates.sh --reuse`
- A kept pass only counts for the same installed Python packages, and never when tests skipped because the database or the C4 packages were missing
- A kept pass of the Python suite only counts while no code outside the desktop app changed, because some of its tests read agent-factory and frontend files
- Changes to exploration logs no longer start any test suite

</details>

## feat(browser): show agents the page after a failed browser command

*Interactive session*

- When an agent's click or input in the browser fails, it now sees what is on the page and can go on from there, instead of guessing again
- Factory agents without a running app are told how to get one
- The canvas's colour swatches have names for screen readers and agents

<details><summary>What changed</summary>

- A shared helper adds a fresh page snapshot to failed element commands, for chats and factory agents
- A lint rule refuses new buttons without a name

</details>

## fix(factory): make debugging a failing test fast and report an agent stuck in it

*Brainstorm plan debug-loops*

- `factory/gates.sh FILE::CASE` runs one case of a bun or vitest file, `--timeout SECONDS` shortens the limit per test, and a failed named test is not run again until a file changes; `--again` forces it.
- When a coder fails the same slow test three times in a row, the wave's orchestrator is told; for a task without an orchestrator the supervisor session is.

## perf(factory): build plan trees only when their cards are open

*Interactive session*

- The Factory panel's Plans list updates with much shorter hitches: finished plans in closed sections no longer cost anything

<details><summary>What changed</summary>

- A plan's tree, chain and agents are built only when its card is open: about 90 ms per update before, under 20 ms now

</details>

## feat(claude-accounts): switch Pi's Claude account in the sidebar

*Interactive session*

- Switch between your Claude subscriptions in the sidebar: **Usage** → **anthropic** lists your accounts, and a click makes one active for Pi on all hosts
- Add another account there with **Add account**: sign in on claude.ai and paste the code. **Copy link** helps to open it in a private window
- A failed sign-in now tells you why
- Links opened from a preview panel no longer end in "refused to connect" on sites such as claude.ai

<details><summary>What changed</summary>

- Accounts not in use are kept in Pi's `auth.json` as `anthropic@<name>` and shared with the other hosts, but only renewed when you switch to them
- The latest switch decides the active account on every host, also on one that was off meanwhile. Of each account the login that ends last is kept
- A switch whose login cannot be renewed puts the previous account back
- New database columns `login_changes.chosen_at` and `login_changes.account`; the logins themselves stay out of the database
- Normal chats use OMP's own login and do not follow the switch
- Preview frames allow the tabs they open to leave the sandbox

</details>

## perf(factory): reload plans without what hangs under ended ones

*Interactive session*

- The Factory panel no longer reloads everything while Plans is open: about 1.2 MB instead of 7.4 MB per update, so the regular freezes get much shorter
- When a document cannot be attached to a chat, your comments stay in the comment bar with the reason instead of going to the document's old chat. Send tries again

<details><summary>What changed</summary>

- `brainstorm.get` takes `held` and leaves out what hangs under ended plans when the page already holds it
- The page falls back to the whole answer with a factory release that does not know `held`

</details>

## feat(frontend): pin sessions to the sidebar inbox with Ctrl+P

*Interactive session*

- Ctrl+P pins or unpins the current session. A pinned one stays in the sidebar's inbox until you unpin it.
- Pinned sessions carry a pin icon in the inbox and the Alt+A panel.
- In the Alt+A panel, Ctrl+P pins the highlighted session.

## feat(latex): write LaTeX from any chat and snap the document in

*Interactive session*

- Write a LaTeX document from any chat: ask for it, name an example by its path, then use **Open in workbench** on the file
- Snap a document beside a chat to attach it: your comments go to that chat, and the chat appears in the document's history
- LaTeX titles are short topics now, with an optional subtitle; speaker notes are written only when you ask
- Markdown and LaTeX files opened from the sidebar get their own tab instead of replacing the agent chat in front

<details><summary>What changed</summary>

- One LaTeX guide, `skills/gigachad-latex/SKILL.md`, serves ordinary and workbench chats
- A chat a document is attached to learns its path with the next message, wherever that is typed
- A rebuild leaves an unchanged PDF untouched
- File links in answers understand paths that start with `~/`

</details>

## refactor(factory): harness-bridge is the only way to run an agent

*Brainstorm plan factory-only-bridge*

- Every factory agent runs as a thread of the engine service gigachad already uses; nothing has to be set in agents.yaml.
- To go back to agents as Pi processes for a short time: `bun src/release.ts rollback <repo>` in packages/agent-factory, as long as the release with Pi processes is still the previous one.
- To go back for good, land a revert of the deletion on master. This wave lands as one commit, so do not revert that commit whole: make the revert from the single changes, which are kept under refs/factory/waves/factory-only-bridge-specification-210-8fd2da7a once the wave has landed, newest first: c07b4674 (the package no longer depends on Pi's schema package), 18a73610 (the core names no Pi package), 070b939d (the documents), c4772ab8 (nothing outside the factory's source names the direct Pi way), then 30859d91 (agents run only as engine threads, the deletion itself). This revert has not been tried. Later changes of this wave touch some of the same files and should stay, so expect conflicts: the fix 'what a run on the final code shows', the merge with the plan's newer work and the fixes of the minor findings.
- Factory agents do not appear in your session lists on desktop or phone; you read them in the factory's views. Sessions you start yourself stay listed, also those that use /factory start.
- When the engine service or an agent's process is lost while a wave builds, the wave blocks and names the engine as the reason, and waves.retry continues its coders and its orchestrator where they were. Before, only the task blocked with a general agent error and waves.retry was refused.

## perf(app): load and transfer less for threads, files and canvases

*Interactive session*

- Pages, threads, folders and canvases load with far less data: the phone's first load is about 80% smaller, and long agent threads open with their newest part first.
- Older messages load as you scroll up or search, and long tool outputs load in full when you open them.
- Folders load as you open them, usually without a wait, and the phone's file search now runs on the host.
- Plots are stored once instead of inside every chat, and image previews are small versions of the picture.
- Reload open windows and the desktop app once, otherwise new plots can be missing there.

<details><summary>What changed</summary>

- Transcript paging: `GET /api/threads/{id}/items` takes `before`, `since` and `whole`; shortened tool outputs are read through `/tool-outputs/{callId}`.
- The thread socket compresses with a 32 KB window.
- `GET /api/fileroots/tree?shallow=true` lists only open folders and one level ahead; `GET /api/fileroots/search` ranks files on the host from a cached listing.
- The thread list re-reads only the threads that changed.
- The markdown renderer, KaTeX, the block editor and the composer's grammars load on use.
- JSON uploads from 2 KB are compressed, and a save answers the text only when it differs from the one sent.
- Canvas snapshots can pack stroke points without loss.
- A LaTeX rebuild without a visible change keeps the published PDF.
- `scripts/compact_stored_data.py` shrinks stored canvas ink and moves plots out of saved chats: run once per database after the deploy, with a fresh backup.

</details>

## feat: passage comments, `$` skills and drag-out floating views

*Interactive session*

- Select text in Markdown, PDFs or chat answers and choose **Ask** for an answer right at the passage, or **Comment** to leave a note
- Comments collect in a bar and go to the agent together; they follow the text when it moves and tell you when it changed
- Pointing at a comment marks the text it refers to in Neovim, for built LaTeX PDFs the source line
- `$` calls a skill in the composer, `/` lists only commands
- Floating views snap in twice as fast and follow the pointer at once when pulled out

<details><summary>What changed</summary>

- One primitive in `src/frontend/components/content/passages` replaces `PassageComments` and the PDF's own version
- Comments are stored per document or chat, survive a reload and follow a renamed file
- Orchestrators may choose the big or the small tier for coders; small is the default, the guidance is `PROMPT_CODER_TIERS`

</details>

# 2026-12-25

## perf(frontend): compress UI and API transfers, ship a smaller sea video

*Interactive session*

- The app loads with about 71% less data on phone and laptop: its code is now sent compressed.
- The animated ocean background is a 1.2 MB download instead of 10.9 MB, and an update no longer makes the browser fetch it again when it has not changed.
- Lists, chats and threads arrive in smaller answers.

<details><summary>What changed</summary>

- Deploys write Brotli and gzip copies of the UI, and the backend serves the one the browser accepts.
- API answers use Brotli where the browser accepts it, gzip otherwise.
- Files that did not change between two deploys keep their version tag.
- The ocean video is 1600×900 instead of 2560×1440 and part of the repository, so a build no longer downloads it.

</details>

## feat(ui): add floating snap views and live Markdown block editing

*Interactive session*

- Canvases, C4 diagrams, plugins, PDFs, images, plots and Markdown open as floating windows. Drag one to the top for its own tab, to the right for the side panel, or to the left to fill the sidebar.
- The Markdown and LaTeX workbench floats and snaps too: the document sits in the window, its chat fills the middle, and unsaved text in Neovim stays.
- Rendered Markdown and Neovim follow each other while you type, in both directions. Text typed in Neovim is still only saved by `:w`.
- Formulas turn into coloured LaTeX while your cursor is in them, also in the chat composer.
- Your old scratch canvas is kept as a named canvas under "general".

<details><summary>What changed</summary>

- `components/ui/snap-view` is the one primitive for floating and snapping views; its README shows how to add a kind of view.
- A view's content stays mounted while it moves, so embedded pages keep their state. Only "Open as tab" loads it again; the workbench keeps its state there as well.
- A document's unsaved text is saved before it moves between tab and window. If that fails, the document stays where it is.
- Closing the window of a workbench document puts it away; "Show document" in the chat's top bar brings it back.
- A page edit in lines that Neovim has not saved yet stays unsaved with them until `:w`.
- Unsaved text in Neovim is kept when the page or an agent changes the line next to it. If both change the same line, the incoming edit wins.
- Open menus lie above floating windows.
- `KeyScope` decides which box a key press belongs to: the one with the focus, or the last used one when nothing has it.
- Unsent canvas strokes are sent again after a move, a close or a lost connection, as long as the page stays open.

</details>

## fix(ui): center modals in the app window instead of the content area

*Interactive session*

- Windows, dialogs and pickers are centred on the whole app and keep their full width, whether the sidebars are open or closed
- The usage window is no longer squeezed into the chat column
- Image previews always open in full above the chat, never cut off at its edge

<details><summary>What changed</summary>

- The shared backdrop no longer measures the space between the sidebars; `ContentArea.tsx` and its registrations are gone
- The image preview and the canvas's save dialog render at the page root and leave the screen with their tab

</details>

## feat(usage): show usage per host and redesign the dashboard

*Interactive session*

- The usage dashboard shows how much each of your hosts used: cost, share and tokens, adding up to the total
- The dashboard is one calm page in gigachad's own style, with the chart at full width
- The breakdown table can be sorted by any column, and each model shows its provider
- The development app counts the other hosts' usage too

<details><summary>What changed</summary>

- `usage_daily` has a `host` column (migration 0044); the first refresh after the update rebuilds the daily sums once
- A request kept on several hosts counts once, for the host whose dashboard is open
- The development backend runs `usage_sync`, which only reads from the other hosts; previews never do
- The "Projects" chart switch is gone: it showed the same chart as "Daily"

</details>

## fix: resolve the conflict of master merged into one-owner-frontend

*Brainstorm plan one-owner-frontend*

- fix: resolve the conflict of master merged into one-owner-frontend

## refactor(app): one owner for each remaining duplicated or mixed concern in the frontend

*Brainstorm plan one-owner-frontend*

- Factory views show the same tokens, cost, duration and task state everywhere, the plan graph included; a waiting task reads "Waiting for supervisor" in the session's factory panel too.
- The phone shows the folder of a project that is tied to it only by name: open /m/files.
- The phone's sessions list names an agent session's place by repository and worktree, like the desktop: open /m/sessions.
- A file picked in an empty chat opens as the tab's content instead of an overlay.
- The shell terminal retries its load and shows a lasting failure; copying from Neovim also works on pages without https.
- The chat beside a document holds a message the agent cannot take yet and sends it later.
- In the browser, opening an agent thread closes its notifications.
- A saved Plotly figure (.plot.json, or a .json written by fig.to_json()) is drawn as a chart in the file finder's preview and in the side panel's read-only file preview, instead of shown as text.
- The phone's chat model picker groups and sorts models like the desktop, with one group per Pi provider such as Anthropic or Mistral: open a chat under /m/sessions and tap the model.
- The Deep Research model choices in the settings menu no longer offer models that are currently unavailable, and list them in the model picker's order.
- Each tab keeps the chat tools chosen in it when the page is reloaded; before, a reload gave every tab the last choice made in any tab. Switch a tool in one of two chat tabs and reload.
- The inline edit and the assistant side panels of editors and PDFs send a request again, at most twice, when the connection drops before the reply starts, as the chat already does; only then do they show the error.

## refactor(frontend): one owner for everything that is written twice

*Brainstorm plan one-owner-frontend*

- The subagent list above the message box is gone; old chats keep their transcript. The cost in brackets in the composer row counts the factory's agents only
- Running factory and memory calls shimmer like other tool calls, and their rows open and close with the same motion
- In the diff of a factory task or a thread's branch, the left and right arrow keys jump between your notes, as in the folder diff
- Mermaid diagrams and mind maps use exactly the app's theme colours; text in light diagrams is darker than before
- A reviewer's window in the web app shows the results of interface checks, as Pi does
- The task timeline names the reason of a round that the map check opened

## fix: architecture editor bugs left by the diagram rebuild

*Brainstorm plan one-owner-frontend*

- Architecture editor: after Ctrl+D or Ctrl+V the new copy is selected, so it can be moved or duplicated again at once, also after it is saved. Try it: select a card and press Ctrl+D twice.
- Architecture editor: in a saved view, copying a top-level card adds nothing any more; before, it wrote a new system into the view's file. Cards inside a frame can still be copied.
- Architecture editor: clicking another file right after an edit shows that file's cards at once, not the previous file's for a moment.

## fix: close the judged leftovers in checks, the factory watcher and desktop zoom

*Brainstorm plan judged-leftovers*

- Desktop app: Ctrl+wheel or a pinch over a diagram, mind map or drawing canvas zooms only that, no longer the whole app. Try it over an architecture diagram.

## refactor(factory): give each remaining step of a landing one owner

*Brainstorm plan merge-queue-package*

- fix: the minor findings of wave merge-queue-package/specification-244
- refactor(factory): give preparing, building and installing a landing a module each
- refactor(factory): publish every landing through one function
- refactor(factory): say what lands and which gates it passes instead of combining flags
- docs(factory): describe the merge-queue package and who owns each step of a landing
- refactor(factory): build every tree without a checkout through one scratch index
- refactor(factory): say what lands and which gates it passes instead of combining flags
- fix: the open minor findings of plan merge-queue-package

## refactor(factory): move the merge queue into a package of its own

*Brainstorm plan merge-queue-package*

- The factory's release status now also counts commits to the workspace packages the factory uses (merge-queue, memory-store, harness-bridge, machine-settings), so it can offer a promotion after a change outside packages/agent-factory. To try it: `bun run release-status` in packages/agent-factory.

## fix: wait for installs during deploys and carry minor findings once

*Interactive session*

- Updates no longer fail when they start while packages are still being installed: the page build waits for the install to finish
- If an install takes longer than 5 minutes or was cut off, the current page stays up and the deploy report says why

<details><summary>What changed</summary>

- `redeploy.sh` waits for the factory's `after_merge` and holds `.git/packages.lock` while it copies `src/frontend/node_modules`
- Packages of an install that was cut off are not taken over
- The development launcher's `npm ci` takes the same lock

</details>

## fix(factory): the open gaps of the landed fixes, and one oversized fix made smaller

*Brainstorm plan fix-leftovers-factory*

- A failed push or deploy after a workspace's merge is told to the session that asked for the merge, also when that session's process was closed meanwhile.
- Uncommitted work of a coder that died in the middle of a merge or rebase is kept under a git ref below refs/factory/ instead of being lost; the log names the ref.

## feat(ui): smooth canvas pan and zoom, colour-code work under way

*Interactive session*

- The drawing canvas pans and zooms as smoothly as the plan graph, also with thousands of strokes
- On a trackpad two fingers now pan the canvas and pinching zooms; a mouse wheel still zooms
- One set of status colours everywhere: blue is running, yellow is reviewing or merging, green is finished
- "Needs you" is a bright dot in every list, so it no longer looks like a review

<details><summary>What changed</summary>

- The canvas camera moves finished layers during a gesture and redraws sharply once it settles
- Diagrams and the canvas share one wheel gesture hook
- New theme colour for work under way, used by the shared status dot

</details>

## fix: resolve the conflict of master merged into factory-on-bridge

*Brainstorm plan factory-on-bridge*

- fix: resolve the conflict of master merged into factory-on-bridge
- fix: the open minor findings of plan factory-on-bridge
- fix(harness-bridge): leave no process of a Pi session behind when the service stops

## feat(factory): every agent role runs well through harness-bridge

*Brainstorm plan factory-on-bridge*

- Nothing changes by default: agents still run as Pi processes. With engine.agents: true in ~/.pi/agent/factory/agents.yaml, waves declared from then on run their agents through harness-bridge; waves already declared keep their way.
- The trial ran the same small plan once each way with real models: both landed it and every role succeeded. Pi processes: 4.63 USD, 418 s. harness-bridge: 3.63 USD, 357 s, with a first model request after 0.4 to 1.4 s (Pi 0.6 to 1.9 s). A coder's memory peak was 169 MB instead of 358 MB. The memory and CPU of reviewers, orchestrators, architects and scouts are not comparable in this run: their shell commands ran outside the measured agent, which has been changed since.
- packages/agent-factory/scripts/compare-ways.ts repeats that comparison with real models (about 10 USD for both ways together) and prints success, start time, memory and cost per role; the records of this trial are in ~/.cache/factory-compare-ways/r3.
- Factory agents run through harness-bridge get only what ~/.pi/agent/factory/agents.yaml gives them, as Pi processes do. ~/.config/agents/place.md says it is meant for factory agents too; that no longer holds. The file was not changed: correct its comment yourself if you want it to be right.
- A message sent to a task that finishes before reading it now comes back to the supervisor as a note instead of being lost.
- The timeline of a task whose coder ran through harness-bridge now shows the coder's messages, as it does for a Pi process.
- The factory's tool server switches to a newly promoted release by itself; it no longer keeps running old code until it is restarted by hand.
- The Pi process of every engine session, your own threads included, runs in a systemd scope of its own (harness-bridge-pi-<uuid>.scope), so systemctl --user lists them one by one.
- A task or workspace review that failed now says why.

## feat(agent-factory): summarize what stands out in the wave analytics

*Interactive session*

- The factory's Analytics tab opens with what stands out: what got worse, what is worth knowing and what got better, each with its comparison and links to the waves behind it
- A daily trend shows cost, time and tasks sent back
- Unusually expensive waves are listed with the role furthest above its usual cost
- The former charts are under "Details"
- Analytics also opens in sessions without waves of their own, and the factory's tabs keep their state when you switch

<details><summary>What changed</summary>

- The factory's `insights` answer has a new optional field `summary`, computed by fixed rules in `packages/agent-factory/src/stats/insights-summary.ts`
- Findings and trend appear once the installed factory release includes this change
- The daily trend replaces the trend per plan

</details>

## fix: resolve the conflict of master merged into perf-app

*Brainstorm plan perf-app*

- fix: resolve the conflict of master merged into perf-app

## fix: resolve the conflict of master merged into perf-app

*Brainstorm plan perf-app*

- fix: resolve the conflict of master merged into perf-app
- fix: the open minor findings of plan perf-app

## perf(app): remove the confirmed repeated work in backend, services and pages

*Brainstorm plan perf-app*

- Thread search needs ripgrep (`rg`) on the host: without it a search answers an error, and a redeploy reports the Pi engine as failed.
- A thread's slash commands load when you first type in its message box; right after opening a thread the list can show as loading for a few seconds.
- Open canvases of a page share one live connection, so more than six canvases and streams in one browser no longer block each other.
- A canvas's edit log keeps 30 days for edits made from now on; a device that was away longer reloads the canvas instead of replaying edits.
- A thread browser's screenshots now lie in that session's own folder and go with the session.
- The repository map viewer's start page shows its counts without loading every graph, and an open map costs no traffic while nothing changes.
- Web search in the plain chat takes one model call less per turn: the chat model plans the search in its tool call.
- The backend installs the diagram service's packages at its start only when their lock file changed; a second build of an unchanged LaTeX document takes about 0.15 s instead of 4.5 s.

## perf(factory-panel): read only what is visible, every 10 seconds

*Brainstorm plan perf-app*

- Factory views read again at most every 10 s after a factory notice; your own actions and a view that becomes visible read at once
- Phone /m/factory: Finished starts with the recent tasks, Show more loads the older ones; Supervisors lists the sessions behind the tasks loaded
- Open questions come from one source on desktop and phone, refreshed every 10 s (phone: was 20 s) while visible and when the window regains focus; a failed read keeps them shown
- A factory task's Changes are read when its Changes or Handoff pane opens, or while it has pending review comments
- A starting preview is no longer polled while the page is hidden

## perf(app): fewer git calls, session reads and editor stalls

*Brainstorm plan perf-app*

- Sidebar: the change counts of worktrees come back in under 0.1 s instead of about 1.5 s on a repository with about 100 worktrees (202 git commands down to 6); worktrees the sidebar does not show are no longer asked. Try: switch tabs with the sidebar open, then select another checkout in a Worktrees folder and see its counts.
- A large diff in the unified layout redraws about nine times faster once loaded (1.30 s to 0.14 s at 13,261 lines); jumping to a file, scrolling up and commenting on a line behave as before. Try: open a big branch diff, choose unified, click a file far down in the changed-files tree.
- Opening a file with a chat reads the chat's transcript once instead of twice; the 'File:' lead line still goes only with the first message. Try: open a Markdown file whose chat has messages, send one more, reload.
- Hovering a long editable Markdown document no longer stalls: the block lookup on a second hover fell from 96 ms to 0.05 ms at 49,063 characters.
- The agent browser's live stream stops while its panel is collapsed or another panel tab is shown, and starts again on expanding or reselecting (open streams while collapsed: 1 before, 0 after).

## feat(network): share usage records and Pi logins across hosts

*Interactive session*

- Log in to Anthropic, Mistral or OpenRouter through Pi on one host, and your other hosts take the login over within seconds. A logout counts everywhere too
- The usage dashboard adds up all your hosts. A request saved on several hosts counts once, and a host that is off still counts
- Threads that started with a skill instead of a message show their content

<details><summary>What changed</summary>

- One host renews a shared login an hour early, so the hosts do not log each other out
- Logins go only to hosts with host access, never to workhorses, and are neither stored in the database nor logged
- Claude Code, Codex and `~/.secrets` stay on each machine
- The background video is downloaded only when it is missing, so a failed download no longer breaks an update
- New migrations: `0042_usage_hosts.sql`, `0043_login_changes.sql`

</details>

## feat(pi): session findings, panel tabs and always-visible screenshots

*Interactive session*

- Findings, Browser, Preview and Factory are now ordinary tabs in the right sidebar
- Scrolling lists in the sidebars end at a thin line instead of fading out
- Findings have a Local/Global switch: this session (default) or the whole repository. Findings from before this change show only under Global
- Browser screenshots stay visible in the chat when process details are closed, the turn is collapsed or the call was pruned

<details><summary>What changed</summary>

- Findings store the session they came from, also those of `/explore` runs in the terminal; this needs a restarted genai-host
- The findings API takes `session` to narrow its answer
- In a narrow sidebar only the active tab shows its name

</details>

## test(harness-bridge): wait for the extension turn before next send

*Interactive session*

- No visible change: a test of the chat commands that sometimes failed for no real reason now waits for the first reply to finish.

## feat(factory): the plan graph gets clearly visible cards, clean lines and waves that open together

*Brainstorm plan graph-polish*

- Factory > Plans > Graph: cards stand out clearly in both themes, and plan, wave and task cards look different
- Opening or closing one wave opens or closes all waves of that plan
- Lines to the same target run together as one line that branches, on evenly spaced columns; select a card to see its own chain
- Building, in review, merging and waiting have a sign and colour of their own, and a card says when it waits for a gate proof, cores, a work folder or a dependency
- A plan that is not approved can be parked in the plans list or in the graph's details: it leaves the graph and Needs you, and can be shown again with "Show parked plans" and unparked
- Cards of architecture diagrams stand out more; everything else there stays as it was
- Screenshots of the check with real plans, in /home/noob/.agent-browser/tmp/screenshots/ (dark, light): wide 1600 px screenshot-1798205280613.png, screenshot-1798205282083.png; sidebar in a 1100 px window screenshot-1798205289700.png, screenshot-1798205291064.png; phone 390 px screenshot-1798205298573.png, screenshot-1798205299816.png

## feat(hosts): sync selections across hosts, reserve machines in tmux

*Interactive session*

- Your theme, background, Neovim setting, models, chat tools and system prompts are now the same on every host; the newest change wins
- A host that was off gets your latest selections once it is back
- Agents can run jobs on your own machines without installing `screen`: they use `tmux`
- Updates no longer fail on outdated frontend packages, and a failing update is retried less often

<details><summary>What changed</summary>

- Keys, logins, chats, projects and panel sizes stay on each host: a synced model answers only where its login exists
- Only the machine owner's account is synced, over `POST /api/settings/sync`; new table `setting_changes`
- Jobs live in gigachad's own server: `tmux -L gigachad ls`. Machines without tmux 3.2 use `screen`
- A catch-up that fails on the same commit waits 15, 45, then 105 minutes and stops after five tries

</details>

## feat(pi): move panel buttons from the top bar into the file panel

*Interactive session*

- Findings, browser, preview and factory moved from the topbar into the right sidebar, as one group of buttons at its top right
- The topbar now only holds context, theme and the sidebar toggle
- The button of the panel you are looking at is highlighted, and the browser button shows a dot while the agent is using it
- The sidebar toggle also opens the sidebar when nothing is open in it yet

## fix(editor): no save overwrites a change made elsewhere, and the other open editor gaps

*Brainstorm plan fix-leftovers-app*

- Uploading a file whose name the project already has is refused and the message names it; the other picked files are uploaded. Try it with the sidebar's upload of the same file twice.
- A `:w` in Neovim no longer overwrites a change that lands while it saves: it is merged, or Neovim says the save was refused and keeps your text.
- A canvas file closed before its drawing could be saved shows the drawing again when you reopen it on the same device, with a message. If the file changed meanwhile, it is not overwritten: the message says so, and Ctrl+S replaces the file with your drawing.
- The scratch canvas keeps what you drew in several tabs.
- Text typed into a canvas note after pasting an image can be undone.
- Attaching a canvas that holds windows to a chat says that the picture leaves them out.
- An open architecture window, diagram and source text, updates when an agent or git changes its files in the project's folder.

## fix(app): the open gaps of the landed fixes in chats, phone and the agent services

*Brainstorm plan fix-leftovers-app*

- Chats no longer start cold because a terminal Pi wrote its usage file
- The phone shows an error notice when a queued message could not start; it disappears by itself after some seconds, as on the desktop
- Sending a message with a referenced PDF whose text extraction failed now fails with a message naming the file
- The phone's factory page loads recent tasks only; older finished ones and their sessions come on request or not at all in the Supervisors list
- The result of opening a brainstorm shows as a factory card

## feat(mobile): filter sessions by project and switch hosts from New

*Interactive session*

- Phone: pick a project at the top of Sessions. It starts on All projects and works together with search and the All, Agents and Chats filters
- Phone: pick the host on the New screen, for agent sessions, chats and factory tasks. Your text and project go along, attached images do not
- New page `.docs/gigachad-network.md`: what the network of your machines does, how it works, how to configure it and what to check when something fails

<details><summary>What changed</summary>

- The Factory and Sessions screens share one header picker
- Desktop and phone share one host list and one hand-over to another host
- Host access and job machines moved from `.docs/deployment.md` to the new page

</details>

## chore(factory): move the huge model tier from Fable to Opus

*Interactive session*

- The factory's architects run on Opus 5.6 instead of Fable 5.2, also in repositories without a setting of their own. Coders and scouts stay on Sonnet 5.6.

## feat(pi): add a Findings panel and settle findings in bulk

*Interactive session*

- **Findings** button next to Factory: see the open findings of a codebase exploration by category and priority, always up to date
- Every confirmed finding now carries its gain and complexity, and a small gain at high complexity is refused
- Settle, close or reopen many findings by number in one step

<details><summary>What changed</summary>

- `memory-store exploration` has `settle`, `close`, `reopen` and `overview`; `resolve` is replaced by `settle` and `close`
- The automatic judges of `repo-map populate --explore` weigh gain and complexity too, by one shared scale
- New routes `/api/pi/findings` and `/api/pi/findings/overview`
- A factory scenario test no longer fails when two waves land in the other order

</details>

## fix(app): the second round of confirmed bugs in chats, phone and app shell

*Brainstorm plan bugs-2-app*

- Escape in an open menu or picker inside a dialog closes only the menu; the dialog and what you typed in it stay. Try it in Factory settings or New factory task
- Alt+R no longer empties a chat; in the OCR panel it still takes a new image
- Saving a document or diagram source that changed elsewhere merges both versions, or says that the same lines changed and saves nothing; saving again in the editor replaces the file
- Saving an edited chat attachment whose source changed elsewhere merges both versions too; if that is not possible nothing is saved, and you open the attachment again to edit its current text
- A canvas file changed elsewhere while you draw stops saving by itself and says so; Ctrl+S replaces the file with your version
- A Markdown file of your own beside a PDF of the same name has its own row in the sidebar and stays when the PDF is deleted
- On the phone, a chat message is answered on the turns other devices added meanwhile; if the chat cannot be read, nothing is sent and your text stays in the message field
- On the phone, sessions are found by name and folder, archived ones appear only in search, Stop and Steer stay available while an agent waits for an answer, and your default model and theme are loaded
- The sidebar follows chats created, moved or deleted on other devices without a reload
- A factory plan can no longer be renamed to the name of a plan that has started; the rename is refused with the reason

## fix(editor): the second round of confirmed bugs in editors, canvas and notebooks

*Brainstorm plan bugs-2-app*

- While Neovim is stopped, the rendered pane keeps following the file, and Restart Neovim opens its current text: an agent's change is no longer lost to a preview edit
- Open canvases follow a file renamed in the sidebar or on another device, in windows and images, and drop it when it is really removed
- Canvas windows and shared canvases say when edits are not saved and offer Retry
- When two people edit a canvas at once, a stroke that arrives just before your own edit is no longer deleted by it
- A second finger or a resting palm no longer moves or drops what you drag on a canvas
- Cards of a read-only architecture view can no longer be edited by keyboard
- The folder diff loads a file again after 'Could not load diff' by itself
- The audience window is black around the slide in the light theme, and a paused slide video shows its play badge
- The canvas's add menu no longer offers canvas files from mounted folders, whose windows could never load

## fix(agents): the second round of confirmed bugs in the agent screens

*Brainstorm plan bugs-2-app*

- Desktop app: a thread that finishes, waits or fails again while out of view now notifies every time. Try it by letting one thread finish twice while another tab is in front.
- Factory panel: renaming an approved plan that still waits for other plans now works, and its specifications follow. A started plan still refuses a new name and says why.
- Settings such as theme and the model picks per harness, changed in another tab, show in open pages at once. Those changed on another device show when the page comes back into view.
- Agent message box: a refused or failed ! command leaves staged text chips in place once instead of twice.

## fix: make the merge gate bash factory/gates.sh pass on security-2

*Brainstorm plan security-2*

- fix: make the merge gate bash factory/gates.sh pass on security-2

## fix(security): close the confirmed gaps in stored files, LaTeX, shared folders and foreign requests

*Brainstorm plan security-2*

- Renaming a project no longer moves its workbench folders (latex/<slug>, markdown/<slug>) when the login has no host access, another user has a project of the same name, or a document of another user contains a path into these folders; the project is renamed, its documents stay under the old folder name and keep working.
- LaTeX builds ignore every latexmkrc (the folder's, ~/.latexmkrc and the system's). Documents without one build as before.
- Findings: 422 fixed by this wave, 525 fixed by this wave, 430 already fixed for stored and host files, this wave adds the transcript images, 678 and 679 already fixed on the target branch (app-wide Origin and Host checks).

## feat(memory-store): findings of an exploration show whether they are resolved

*Brainstorm plan findings-resolved*

- `memory-store exploration resolve <exploration> <finding id>` marks a finding fixed, obsolete or dropped, with the commit it was checked at and a one-line reason; `reopen` takes it back. The verdict stays.
- `memory-store exploration report` and `list` show open findings only, with counts of open and resolved per kind; `--all` shows everything.
- `repo-map populate --explore <new name>` tells its finders which findings earlier explorations already hold. One marked fixed or obsolete is recorded again as a new finding when a finder still sees the problem; one dropped on purpose is not.

## fix(factory): a waiting test suite is overtaken for one minute at most

*Factory task*

## fix: resolve the conflict of master merged into bugs-2-backend

*Brainstorm plan bugs-2-backend*

- fix: resolve the conflict of master merged into bugs-2-backend

## fix(backend): the second round of confirmed bugs in the backend

*Brainstorm plan bugs-2-backend*

- Branching, merging, moving or deleting a chat no longer drops a turn another device adds at the same moment, and an old page can no longer overwrite a moved chat.
- When merging a chat branch is refused, its row in the sidebar now says why.
- Editing a file in the Markdown workbench's preview, or in the phone's source editor, keeps changes made to the file on disk meanwhile. Try it: change one paragraph in the preview while an agent edits another.
- The `<n> running` control in an agent thread opens the processes that thread runs. Try it: have the agent start a long command with its terminal tool, then click the control.
- A folder you unmount stays unmounted, even when agent threads ran in it. Mounting it by hand brings it back.
- Thread search finds your older threads too, however many other sessions the machine holds.
- Stop in a chat really ends the model call and a running deep research.
- A diff that is too large says which files it leaves out, on the desktop and on the phone.
- Diffs also show files that are not UTF-8 text encoded.
- Saving a file with Windows line endings changes only the lines you edited.
- On the factory board, deleting a task with unmerged work asks `Delete anyway`.
- A `!` command that leaves a process in the background answers at once, and the process goes on. Try it: `!sleep 60 & echo started`.
- Terminals, Neovim, notebooks and plugins started in the app no longer see the backend's database credentials.
- In a notebook on the app's own kernel, `!pip` and `!python` no longer use the backend's Python environment. Use `%pip` to install into the kernel.
- The Tutor prompt is corrected for new installations only. Your stored copy keeps the old text: edit the two passages on visuals in the app's prompt editor, following templates/prompts/tutor.md.

## fix(services): the second round of confirmed bugs in the agent engine and services

*Brainstorm plan bugs-2-backend*

- A coding session in the app is woken for the factory work it started also after its idle agent process was closed (about 30 minutes without use): the notice arrives as a short line in the conversation and starts a turn where a card would have. To try: start a wave from a coding thread, leave the thread idle until its process is closed, and let the wave finish.
- The factory's tool server now runs without an `engine` key in ~/.pi/agent/factory/agents.yaml: it connects to the Pi service that already runs and never starts one. Supervisor grants work without the key as well; running agents as engine threads still needs `engine.agents: true`.
- Deleting an agent thread ends the terminal processes it started and removes their log files. To try: start a long-running process in a thread with the terminal tool, delete the thread, and look for the process.
- A message that was queued behind a running turn and then cannot start its own turn now shows an error notice in the conversation instead of vanishing.
- A status line, an exit report of a terminal process or a widget an agent sends while the backend restarts is sent again once the backend answers, in the order it was sent.

## chore(factory): raise merge batch size from 2 to 4

*Interactive session*

- Up to four merges waiting for the same branch now share one full test run instead of two, so several plans finishing close together land sooner.

<details><summary>What changed</summary>

- `factory.yaml`: `merge_batch` raised from 2 to 4. If a shared run fails, each merge is tested on its own as before.

</details>

## feat(network): run gigachad on several hosts and share their compute

*Interactive session*

- Pick the host in the composer through its computer icon: that host's gigachad opens with your draft text
- Agents can run GPU and CPU jobs on your workhorses over SSH; jobs survive a dropped connection
- Settings, "gigachad network" shows your machines on a map with their live load
- An update landed on one host reaches the others; a host that was offline catches up by itself
- The agent browser and preview buttons moved from the composer to the topbar, and the preview has an eye icon

<details><summary>What changed</summary>

- Every host serves its own frontend, built by `redeploy.sh`; the last five builds stay for pages still open on them
- `redeploy.sh catch-up` runs by a timer every 15 minutes and repeats steps that failed earlier
- When two hosts land at once, both changes are tested together before the push
- Jobs run in `screen` on the workhorse through `scripts/machine-job.sh`, without production's secrets
- Once per host: run `deploy/install-systemd-service.sh`, then `systemctl --user start gigachad-bot-catch-up.timer`

</details>

## chore(factory): run coders and scouts on Sonnet instead of Opus

*Interactive session*

- New factory tasks and scouts in this repository run on Sonnet 5.6. Reviewers and orchestrators stay on Opus, architects on Fable.
- Waves that are already running keep the models they started with.

<details><summary>What changed</summary>

- `factory.yaml`: the `small` tier is `anthropic/claude-sonnet-5-6`, `roles.coder` is `[small]` and `roles.scout` is `small`.
- A task that names the tier `big` for its coder is refused.

</details>

## perf(factory): stop reading and proving what is already known

*Brainstorm plan perf-factory*

- tasks.list and the factory board answer the unfinished and recent tasks by default; the whole history comes with `all: true`, on the board behind "Show all"
- A session without own factory work hears factory news up to 60 s later; after its own factory call it looks at once
- A wave that starts on a commit a plan's landing produced runs no second gate proof
- A failed factory/gates.sh run whose failures it reran itself (failed frontend test files, package test files) or that cannot end differently (lint, types, openapi) is no longer repeated whole by the factory; after any other failure the whole run is repeated as before
- Insights and the plan report show a gate step's run on a change's own tests as a row of its own, `FACTORY_OWN_TESTS=1 <command>`
- A branch whose factory.yaml is a directory is no longer offered as a workspace target
- `factory/gates.sh --changed` on Python files alone runs no TypeScript type check
- `waves.list` takes `parts` (the whole keys and the short parts waveRows, activeAgents, cost); without it the answer is the full one as before. The app's board and Pi tab ask only for the parts they show
- A Pi session in print, JSON or RPC mode and an engine-thread supervisor build no work tree on their looks; only the terminal UI, which draws the widget, does

## perf(factory): wake supervisors by news and read single records

*Brainstorm plan perf-factory*

- Supervisors look only when a task, wave, check, scout, landing or plan reports something new, so the machine carries less load while many agents work: on a test store 7 looks instead of 61 in two minutes, with about a tenth of the CPU. Nothing has to be done differently.

## feat(gates): type-check the Python code and guard its package boundaries

*Brainstorm plan python-checks*

- factory/gates.sh now also finds Python type errors (types step) and imports of backend in lib or import cycles (lint step). Try it: leave out a required argument of a call in src/lib and run factory/gates.sh types.
- Moving or renaming a document that another device has moved or deleted meanwhile now answers with a conflict that says to reload, and changes nothing. Before, it failed with an internal error.

## fix(factory): the second round of confirmed bugs in the factory

*Brainstorm plan bugs-2-factory*

- When a session's merge could not be pushed or its deploy failed, that session is told, with the end of the log
- A plan that has started can no longer be renamed, and not deleted while it runs or is stuck; the brainstorm panel shows the reason
- A plan cut off by a reboot during its architect turn or its landing goes on by itself within a few minutes; after three architect turns cut off in a row it shows as stuck instead
- A finished plan also lands when its last open wave was cancelled or when a specification was moved to another wave
- The changes shown for a factory task that builds on unmerged tasks hold only its own files
- App threads that supervise the factory get notices in full, and only those that need an answer start a turn

## fix(factory): one process decides for all who gets cores

*Brainstorm plan bugs-2-factory*

- Commands waiting for cores start as soon as cores are free for them, also beside sessions that still run an older factory release

## perf(tests): cut the test suite's remaining CPU time with mocks and cheaper setup

*Brainstorm plan test-mockup-speedup*

- A full run of the Python, frontend and package tests now uses about 28 % less CPU time (982 > 706 CPU seconds, means of three runs each, measured before the latest syncs with the target). To see today's figures, run factory/gates.sh python frontend genai-host packages, then factory/gates.sh --times.

## fix: resolve the conflict of master merged into graph-experience

*Brainstorm plan graph-experience*

- fix: resolve the conflict of master merged into graph-experience

## feat(factory): the plan graph becomes an excellent, informative overview to steer by

*Brainstorm plan graph-experience*

- Plan graph (Factory panel, Plans, Graph): cards show state, progress, who works and what holds a plan up, also for work inside closed plans. Zoomed out they show less in larger type; blocked cards and cards that need you are tinted.
- Press a card to open its details beside the graph, or below it in a narrow panel: open decisions to answer right there, what blocks it, agents at work, links to other cards, and approving or changing a plan.
- A blocked plan, wave or task now reads `Blocked`. `Needs you` appears only where a decision of yours is open, and a plan still without specifications no longer asks for your approval.
- `bash factory/preview.sh plans <preview url>` fills a preview of the app with a copy of your real plans, to try the graph without touching real work.

## refactor(frontend): one set of diagram parts for the plan graph and the architecture editor

*Brainstorm plan graph-experience*

- Architecture diagrams have a new, flat look in the app's own style instead of the hand-drawn one. To try it: open a project's architecture and switch between light and dark theme.
- Moving around an architecture diagram is easier: two fingers on the trackpad pan, pinch or the mouse wheel zooms at the pointer, dragging the background pans, and arrow keys and + - 0 work once you clicked the background.
- Selecting an element or a connection in an architecture diagram opens its details at the right, on narrow screens as a sheet from below that can be pulled down. Once closed, the details stay closed until you open them again from the toolbar.
- Selecting an element in an architecture diagram also highlights its connections, so you can follow them through a dense diagram.
- Zoomed out, architecture cards show only their title, in larger letters, and lines and borders get thicker. Connection labels grow first and disappear further out. This also holds for a diagram in a window on a canvas when you zoom the canvas.
- Architecture diagrams and the plan graph can be zoomed out twice as far as before, so larger ones fit on the screen.
- The button Add node puts a new card in a free place, in the part of the diagram you see if there is room, no longer on top of or inside another card.
- Adding several cards quickly one after another no longer creates an element twice. Before, naming a new card and pressing Add node right away left a hidden copy behind it. Copies from before are still in your diagrams: look for elements with the same title whose name ends in a number.
- A connection between elements inside a system can now be given a label by double click, and the label can be cleared again. Before, a first label was refused with an error and lost.
- Switching between angled and curved connections keeps the bends you made by hand; before, it removed them.
- In a narrow architecture window the file tree lies over the diagram instead of squeezing it, and makes way once you pick a file.
- Opening all plans at once in the plan graph blocks the page far shorter: under half a second instead of about two to three, measured with 50 plans of 20 tasks. The cards appear first, the connections settle into their final course within the next seconds.

## fix(factory): test runs started outside the factory keep to the cores they booked

*Brainstorm plan test-cores*

- factory/gates.sh started from a chat, a terminal or tmux waits once for its cores and then stays within them: 8 cores for a full suite with 8 workers per test runner, fewer for a small run. Try `factory/gates.sh --affected` in a tmux window
- Where the limit cannot be enforced, one line on the terminal says so after the command has ended
- A test run started inside a CPU-limited scope no longer holds up everyone else's test runs: every process counts the machine's real cores. Try `scripts/machine-settings.sh get cores` in such a scope

## fix: resolve the conflict of master merged into bugs-app

*Brainstorm plan bugs-app*

- fix: resolve the conflict of master merged into bugs-app
- test(mobile): expect the stored path of a sent image

## fix: resolve the conflict of master merged into bugs-app

*Brainstorm plan bugs-app*

- fix: resolve the conflict of master merged into bugs-app

## fix: agent threads and the factory's screens do what they show

*Brainstorm plan bugs-app*

- Factory settings dialog: Save works and stores the factory models list. The repository's settings are shown read-only with the place where they change (factory.yaml on the default branch). Try it: factory board, 'Factory settings'.
- New factory task on the desktop: the title must have the form 'feat: what changes'; the dialog says so and keeps Start off until it does.
- A task's Handoff pane and brief show the coder's handoff instead of its commit message, on the desktop and the phone; a reloaded task screen shows its session, and a task whose start died shows as interrupted.
- /btw shows its answer in sessions that only read the main checkout.
- A malformed web address in an agent's answer no longer breaks the tab.
- A waiting message taken back, or returned by Stop, comes back with its images, on the desktop and the phone; on the desktop it is placed after what you typed meanwhile. A skill message comes back as the short /skill: call.
- Search in an agent thread: Next and Previous step through every match in the thread, and a match in hidden text scrolls to its turn.
- Keys typed into the agent's browser while you hold control no longer switch or close the app's tabs, and a typed 'f' no longer opens the click hints.
- An empty chat with a folder picked refuses a first message with files other than images, with a notice; the draft stays.
- A thread that failed to load once tries again by itself.
- A session archived and then restored shows in the Alt+A picker again.
- In a plan's document, text left in an open editor is no longer saved into another specification after a tab switch.
- The 'Received' card of a supervisor thread names only the brainstorm records that changed.
- Expanded factory calls in coding threads show their card instead of plain text.

## fix: chats, documents and the phone lose or misshow nothing

*Brainstorm plan bugs-app*

- On the phone, a new factory task needs a first line like "fix: keep the draft" or "feat: add dark mode"; any other first line is named on the screen with the form it needs, and your text stays. Before, the factory refused such a task
- A chat open on two devices keeps the turns of both: a new message is added after the other device's, editing an earlier question there is refused with a message. Try it with one saved chat in two windows
- A saved chat that cannot be loaded says so and offers a retry, and nothing can be sent into it before it is loaded
- An open document that is moved to another project or folder stays open at its new place, also on your other devices, and saving it no longer recreates the old file
- In the plain text editor (not Neovim), saving a file of a mounted folder that changed on disk meanwhile merges both changes; if both changed the same or directly neighbouring lines the save is refused with a message, and saving again replaces the file
- An open canvas has a share button in the top bar that creates, copies, replaces and revokes a public link; whoever has the link can draw on the canvas
- The search domain filter and instructions stand in a section of their own in the settings menu while web search is on, no longer under Deep Research
- A failed model call is shown as an error in the edit chats, the PDF chat, the OCR chat and the Ctrl+I panel, and offers no Apply
- A chat reply that fails while the model is still reasoning shows its error as the answer, on desktop and phone, instead of hiding it in the folded reasoning
- Clicking a notification of an agent thread that has no open tab opens it, and notifications name the thread's title instead of the repository's folder
- On the phone: reasoning is folded apart from the answer, a changed document or a running agent no longer moves what you read, and text typed while a message is being sent stays
- A notebook opened beside another one runs and shows its own controls: in the file panel they stand in the panel's header

## fix: canvas, editors and architecture text keep what was drawn and written

*Brainstorm plan bugs-app*

- Saving a .c4 source with a mistyped name is refused with file, line and name; before, the connection or view around the typo was deleted. To try it: misspell a connection's target and press Ctrl+S.
- Adding a description in the diagram works for elements whose body is written on one line.
- A diagram shows changes an agent or a git checkout made to its files once you switch tabs or open it again.
- Canvas: strokes moved inside a nested canvas stay there, the eraser stops when you release it, and Undo takes back note typing but not what another device added meanwhile.
- Canvas: typing, Ctrl+Z and pasted images act only on the canvas or text field you are in, also with canvases nested in each other or a chat beside them.
- Canvas: a note you start by typing on the empty canvas keeps the order of its letters. To try it: click the empty canvas and type "hi".
- Closing one tab no longer overwrites a scratch drawing made in another tab.
- The browser text editor keeps line numbers beside their lines when text wraps, and Ctrl+I opens right below the selection.
- Text view, assistant and agent chat of a project's PDF use that PDF's own text, also when another project has a PDF of the same name.
- A project's PDF attached to a chat now gives the model its text; before, the model never got it. A message sent before the text is extracted still goes out without it.
- The annotated PDF download shows notes written beside a page; such a page becomes larger in the file.
- A review of a task's or thread's diff sends the agent every selected line, marks removed lines as old, and says when a commented line can no longer be found. Reviews sent from the phone use the same text.
- Attaching a canvas that cannot be turned into a picture shows a message in the chat instead of doing nothing.
- When the terminal cannot be loaded, its window shows a message and a restart button instead of staying black.

## build(python): add ty and import-linter as development dependencies

*Brainstorm plan python-check-tools*

- After the plan has landed and the after_merge hook has run `uv sync --locked` in the main checkout, `ty` and `import-linter` (command `lint-imports`) are available in the main checkout's .venv and through it in every worktree; try `.venv/bin/ty --version` and `.venv/bin/lint-imports --version`. No check runs them yet.

## fix: the factory's own bugs in waves, plans, slots and reports

*Brainstorm plan bugs-factory*

- While a wave is still being planned, its running tasks take messages and blocked ones can be retried
- A plan landing whose process was killed, for example by a crash or restart, is finished by itself (push, deploy step, report), within about 5 minutes while the backend runs
- Uncommitted work of an agent that died stays in its folder when saving it fails; the error names the folder
- The models and tiers a wave was started with now also hold for its reviewer and orchestrator; changing the repository's settings reaches only waves started afterwards
- A wave whose tasks were all cancelled now reports its end and why
- A plan's report lists only the failed tool calls of the sessions that started the plan or one of its waves, no longer those of every session on the machine
- A merge conflict in factory.yaml is now resolved by the factory's own conflict task instead of blocking the wave or the plan's landing for good

## fix: resolve the conflict of master merged into bugs-backend-and-services

*Brainstorm plan bugs-backend-and-services*

- fix: resolve the conflict of master merged into bugs-backend-and-services

## fix: engine, completions and repo map bugs, one owner per rule

*Brainstorm plan bugs-backend-and-services*

- After a deploy, a change inside the agent engine takes effect by itself as soon as no agent is working; running turns finish first
- /files in a coding thread opens the picked file in the file panel; other messages that Pi extensions display now also appear in the conversation, also in old threads
- Turns made in a terminal Pi stay in the thread when its model is changed in the app, and a terminal Pi in the same folder no longer blocks the next message, a command or the message after a side question in a new thread
- Existing threads pick up added or removed personal skills and changed copied settings before their next turn
- repo-map populate treats a known repository name before a folder of that name, and covers the whole repository when run from a subdirectory; to populate a linked worktree, pass its path (for example . inside it)

## fix: close the browser gaps and the backend's bugs

*Brainstorm plan bugs-backend-and-services*

- Web pages you have not listed in GIGACHAD_CORS_ORIGINS can no longer send requests to the app under your login.
- The app and the factory previews open only under localhost, this machine's own Tailscale name and the addresses in GIGACHAD_CORS_ORIGINS. Any other name gets a refusal that says which host it was and where to list it.
- After changing GIGACHAD_CORS_ORIGINS or the machine file, restart both services: systemctl --user restart gigachad-bot.service gigachad-bot-preview-gate.service
- An HTML file opened by its raw address shows without its scripts; PDFs and images open as before.
- When the text of an attached PDF cannot be extracted, the model is not asked: your question stays in the chat with an error below it, and you retry by editing the question. Before, it went out without the text.
- Overruling a decision in 'Decided for you' now sends your correction to the session that took it.
- In a branched or merged chat, an earlier image you switch on again reaches the model as the picture you see.
- Removing an image that a branch copied from its parent chat no longer deletes the branch's own image of the same name.
- Deleting an agent thread also deletes its /btw side questions.
- Factory tasks can no longer change factory.yaml; you or a session of yours changes it.

## feat(chat): comment on or ask about a selected answer passage

*Interactive session*

- Select text in an answer and click the bubble to comment on it or ask about it
- **Comment** (Enter) collects notes above the message field, each with its passage; they go out together with your next message and survive a reload
- **Ask** (Ctrl+Enter) sends the question and the passage to btw in agent sessions: the answer opens beside the chat and stays out of the history
- Normal chats and agent chats beside a document offer Comment only
- Naming a new chat keeps the text and comments you had not sent yet

<details><summary>What changed</summary>

- `PassageComments` is the shared piece for commenting on selected text; a viewer plugs in by telling which passage is selected and where it is from
- The PDF question card uses the same card component; PDF and diff notes otherwise work as before
- Formulas and code in a passage are passed on as their source, code with its line breaks
- A comment that starts with a slash is sent as a message, never run as a command

</details>

## fix(harness-bridge): honor tool cancels and changes during turn start

*Interactive session*

- Pressing Stop in Pi now also ends the gigachad tool that is running, such as a browser action, instead of leaving it working in the background.
- Renaming a session or switching its model just as its agent starts no longer shows an error: the change goes through as soon as the agent is up.

<details><summary>What changed</summary>

- The tool server handles MCP cancel notifications, and a session can only cancel its own calls.
- If two Pi processes of one session use the same call number at the same time, a cancel ends neither.
- Takes effect once `genai-host` has restarted and Pi's background service has updated, which happens when no agent is running.

</details>

## chore(factory): share one gate run between up to two waiting merges

*Interactive session*

- Two merges waiting for the same branch now share one test run, so a full merge queue should clear faster
- If the shared run fails, each merge is tested alone, so a broken change does not block the other one
- Chat sessions opened before the factory update may need `/reload` before they start waves or tasks in this repository

<details><summary>What changed</summary>

- `factory.yaml` sets `merge_batch: 2`

</details>

## fix: resolve the conflict of master merged into central-worktree

*Brainstorm plan central-worktree*

- fix: resolve the conflict of master merged into central-worktree
- fix: the open minor findings of plan central-worktree

## refactor(factory): one set of rules for every central branch

*Brainstorm plan central-worktree*

- A wave without a plan that lands on the repository's default branch is now pushed, followed by `hooks.after_land` (here: the redeploy) and gets the module map rendered, like a plan's or a chat's landing there. Try it: land a lone wave on master and watch the push and the hook.
- A chat (workspace) opened on a plan's central branch now receives what a sync run started at the plan's target brings down, in the same run as the plan and its waves.
- A chat that lands on a side branch or on a plan's central branch no longer commits `.docs/` map pages there; they are rendered when that branch reaches the default branch.
- A failed map render, or an `after_land` hook that does not start, after a wave's landing reaches the wave's supervisor as a note; the landing stands.

## refactor(factory): bundle everything about central branches and worktrees in one folder

*Brainstorm plan central-worktree*

- Starting a plan whose name still has an old worktree with uncommitted changes is now refused with that worktree's path; before, the changes were deleted. Commit or discard them there, then start the plan again.

## feat(sessions): rename sessions, mark supervisors, non-blocking asks

*Interactive session*

- Rename a session from the inbox with the pen next to archive; the name is saved as Pi's own session name
- Sessions that started a factory wave show a slightly larger dot
- Agents asking each other through intercom no longer block: the reply wakes the sender when it arrives
- Tool calls longer than 60 seconds, such as the browser or a request for a secret, no longer time out in Pi
- Intercom's session list shows running and recent sessions only, with a search over all

<details><summary>What changed</summary>

- The tool server sends progress every 15 seconds to clients that ask for it
- Intercom `ask` has no `timeoutSeconds` any more, and a message or reply that cannot be delivered reports an error
- New engine operation `rename` and route `PUT /{thread_id}/title`; a rename does not count as activity
- A session's name is the latest one in its file, so it outlives a rewind, as in Pi itself
- `AGENTS.md`: a session with its own worktree edits only there and checks its own preview

</details>

## feat(mobile): run agents, factory, files and reviews from the phone

*Interactive session*

- Use gigachad from your phone at `/m`: agent sessions, chats, files, workbench and factory, with whatever needs you on top
- Start an agent, a chat or a factory task from the phone, with photos and dictation, and steer or queue messages while it runs
- Read and edit files, and see LaTeX as PDF or source with an agent in a panel below it
- Open the widgets, files and app previews an agent shows you full screen, and return to the same place in the chat
- Attaching several images to a chat at once no longer loses some of them, on the desktop too

<details><summary>What changed</summary>

- Drafts and messages being sent live outside the phone's screens, so unsent text survives leaving or reloading
- Chat uploads find their free name and store the file under one lock
- The desktop's preview panel is split into parts that the phone shares
- The microphone button no longer submits a surrounding form
- Canvases are view-only on the phone

</details>

## feat(insights): show failed gate runs and the merge batch gate

*Interactive session*

- Analytics shows how many gate runs failed, in a new "failed" column of the "Gate time by kind" table
- Test runs shared by several merges get their own "merge batch" row, so their failures are not mixed with those of single merges

<details><summary>What changed</summary>

- The factory answer types in the frontend are synced with factory release `ce0289c7a`
- Merge batching itself stays off until `merge_batch` is set in `factory.yaml`

</details>

## test: cover the crucial parts of the app that no test guards

*Brainstorm plan test-addition*

- Pages of other websites can no longer act on this machine through your browser, for example start a redeploy
- Dictation and the model lists need a login, and the app no longer shows or renames its own secret files in the file view
- Creating a document, canvas or prompt under a taken name shows an error instead of emptying the existing one, and a board card that could not be added keeps its typed text. Try it with two canvases of the same name
- Saving a chat under a taken name shows an error, a failed automatic save says why, and a stopped or failed answer is saved together with its question
- A chat you name while its reply is still running keeps the whole reply
- Branching a chat keeps messages that were not saved yet, a failed branch says why, and the branch opens in the tab you started it from
- Merging a chat branch keeps its uploaded files and plots, and no longer shows the question at the branch point twice
- Images and files in a project's chats still load after you rename the project
- Two projects created or changed at the same moment are both kept
- When the quota of one model provider cannot be read, the sidebar still shows the usage of the others
- A save to a file in a mounted folder either works completely or leaves the old file as it was, also when the app crashes or the disk is full
- The last strokes on a canvas are saved when you close it right away, and a canvas file on disk that cannot be saved says so
- Text typed while a file is being saved stays, and a text or canvas file that cannot be read shows an error instead of opening blank and being overwritten
- A setting that could not be saved goes back to its stored value instead of looking saved
- Shell variables such as "$HOME" "$PATH" no longer turn into a formula while you type a message
- A broken models.json no longer makes your Ollama models disappear while the app runs
- Production comes back by itself after the backend crashes, and a slow or failed backend start no longer leaves the rest of a deploy undone
- A deploy also restarts genai-host when only the packages it runs have changed. Before, the old code kept running
- A session's merge refuses while protected files have uncommitted changes and names them, instead of dropping them. Work edited during the merge stays on the session's branch, and the session names it
- A merge that was waiting for a message of yours when the app stopped ends with a notice and can be started again. Before, it stayed pending without a word
- Deleting a merged factory task is refused, and the task kept, when its code cannot be reverted cleanly on its own branch, for example with another branch checked out

## feat(factory): share one gate run between queued merges

*Interactive session*

- Type checks run on TypeScript 7: a frontend check took about 1 second instead of 30 in a trial
- Merges waiting for the same branch can share one test run, so a full merge queue clears faster. This is off until `merge_batch` is set in `factory.yaml`
- If a shared test run fails, each merge is tested alone, so a broken change does not block the good ones
- The factory's text report now shows how many test runs failed, with shared runs listed separately

<details><summary>What changed</summary>

- `typescript-7` is installed beside TypeScript 5.9. ESLint, `openapi-typescript` and `next build` stay on 5.9
- New setting `merge_batch` in `factory.yaml`, default 1 (every merge tests alone)
- New gate kind `merge_batch` in the run facts with the number of merges tested together, and a `failed` count per gate kind in the `insights` answer

</details>

## feat(inbox): group sessions by need and show reviews and merges

*Interactive session*

- The sidebar inbox groups sessions into **Needs you**, **Running** and **Recent**, with title, project and age on one line.
- A pulsing yellow dot marks sessions whose work is being reviewed or merged, in the inbox and in the bar above a session.
- Finished sessions stay in the inbox until you have read them, and running ones until they are done.
- Alt+A shows the project and worktree instead of the full path.

<details><summary>What changed</summary>

- One shared `SessionCard` with `density="compact" | "spacious"` draws the inbox, agent, chat and tab lists.
- A failed first read of a session's worktree is retried, and unchanged answers no longer redraw the inbox.

</details>

## fix(pi): keep card titles readable beside facts and approval controls

*Interactive session*

- Ideas in the Factory sidebar are readable again: the title uses the full width, and the links to its plans wrap onto a line below.
- Idea titles have a calmer color and brighten when you hover over them.
- Plans waiting for approval keep their name readable in a narrow sidebar: the approval controls sit below the name.

## fix: imports of all source files, two unreliable tests, one Ollama address per app

*Brainstorm plan small-leftovers*

- Checks of a change select only the affected tests where they used to run whole steps because of a valid TypeScript file the repo map could not read. In the coder's measurement a change to PresenterView.tsx selects 2 test files instead of 279. Try: factory/gates.sh --affected after changing src/frontend/features/latex/present/PresenterView.tsx.
- A message sent to an agent thread right after its turn ended is no longer refused with 'Session ... is running a turn'.
- A factory wave whose conflict with its target was solved by a merge commit passes its review and lands, instead of running into the same conflict again and blocking.

## test: delete obsolete tests and merge those that differ only in data

*Brainstorm plan test-deletion-and-merge*

- The test suites hold 325 fewer test declarations and 3,593 fewer lines, without losing a behaviour that matters; the app looks and behaves as before.

# 2026-12-24

## feat(conversation): show purpose, result size and run time on tool rows

*Interactive session*

- Shell calls in agent threads say what they are for, e.g. "Run the frontend tests"; the command itself is inside the opened row
- Every tool row shows how long the tool really ran, and counts up while it runs
- A second column estimates how many tokens a result adds to the agent's context
- Closed rows no longer show raw output lines; open a row to watch the live output

<details><summary>What changed</summary>

- The engine passes on the run time Pi saves with each tool result, also for older threads
- The engine adds an optional `description` to Pi's `bash` tool, unless another extension already replaced that tool
- Live activity events carry the start time of each running call
- Long durations read `20m 5s` instead of `1205s`, also in the factory views
- Descriptions and times appear once the Pi service was replaced, which waits until no session runs

</details>

## fix(harness-bridge): load the engine's Pi extensions from copies made at service start

*Direct commit*

- A deploy no longer mixes versions in a running engine, which could leave a new session waiting forever
- Changed extensions reach sessions with the next start of the engine service

## feat(pi): show agents, time, cost and progress in the plan graph

*Interactive session*

- The app no longer freezes for about a second again and again while the Factory sidebar is open. Changes made by the factory can appear there up to about 10 seconds later; your own changes still show at once
- The plan graph shows agents, time, cost and phase on its cards, and counts above it lead to the plans that need you, run or wait. Finished plans come last
- Undo on a canvas works again after your strokes were synced
- The small assistants and OCR no longer show a model's thoughts or write them into your document
- A PDF chat tells you when the text could not be extracted, and the usage dashboard opens above the message box

<details><summary>What changed</summary>

- The plan overview looks up child rows by index instead of walking the whole graph for every row: about 48 ms instead of 880 ms on the real data
- Factory notices reload the brainstorm at most every 10 seconds
- The plan graph's types come from the factory's published answers; the hand-written copy is gone
- `answerSegments.ts` moved to `src/frontend/lib`, since several features use it
- The workbench API reports a failed PDF text extraction as a state of its own

</details>

## refactor(settings): define ports, addresses and home folders once

*Brainstorm plan machine-settings*

- Before this lands, create ~/.config/gigachad-bot/machine.yaml with the two lines `name: gigachad-backend` and `tailnet: tail8cc40f.ts.net` (the host name rechenknecht420 differs from the tailnet name). Without it the development app no longer loads its dev assets over the tailnet (port 8447). Check with scripts/machine-settings.sh.
- Env file ~/.config/gigachad-bot/env, entries you can remove: GIGACHAD_STORE and GIGACHAD_OMP_WEB_FRAME_URL (read by nothing), GIGACHAD_DATABASE_URL (the launcher always replaces it), SSH_CUBE_1 (same value in ~/.secrets, read by nothing here), and GIGACHAD_PREVIEW_URL, but only once the machine file exists: without it previews get a loopback address other devices cannot open.
- GEMINI_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY and NVIDIA_NIM_API_KEY are in both the env file and ~/.secrets with equal values. Remove one from the env file only if no agent thread takes that provider's key from the environment: the Pi engine's unit reads the env file but not ~/.secrets.
- The development unit is in the repository; on a new machine install it from the main checkout with deploy/install-systemd-service.sh --development.
- The explorer's REPO_MAP_ALLOW_HOST in ~/.config/repo-map-explorer.env still wins, but is optional once the machine file names `name` and `tailnet`.
- `npm run dev` started by hand in src/frontend now opens port 3000 (Next's default); use ./run-frontend.sh for 2999.

## feat(settings): one file describes the machine and its capacity

*Brainstorm plan machine-settings*

- scripts/machine-settings.sh prints every capacity setting of this machine; change one in ~/.config/gigachad-bot/machine.yaml (the entries are listed in packages/machine-settings/README.md)

## fix(factory): core budget, previews and standings left wrong by the last plans

*Brainstorm plan review-leftovers*

- The plan terminal-session-import reads done instead of running, without an edit of its records; plans that wait for such a plan can start. To see it: open the plan graph once the new factory release runs.
- A plan with work left in a repository whose folder no longer exists reads stuck and names the repository.

## fix(harness-bridge): no run is missed, started or slowed down by the Pi service's own bookkeeping

*Brainstorm plan review-leftovers*

- A message steered in right after a stop no longer gets lost and no longer runs in the stopped turn: it starts the next turn. To try it: stop a running agent and send a message at once

## feat(threads): show tool calls as code, restore taken-back shell output

*Interactive session*

- Tool calls are easier to read: clear names such as Edit, Shell and Browser, with the result at the end of the row
- Edits show as real diffs with line numbers and syntax colours, and a file fills in while the agent writes it
- Shell output looks like a terminal, with errors, passes, paths and numbers in colour; long output shows its end first
- Folded conversation parts that contain further folds open step by step
- Removing or editing a waiting message no longer loses the output of a `!` command sent with it, and the activity line above the composer is gone

<details><summary>What changed</summary>

- `context_folded` children are read in the engine's `from`/`to` form, at any depth
- A message taken off the queue marks its `!` output and widget errors as pending again
- A database error in a thread's event relay reaches the browser as an error, so it reconnects

</details>

## perf(tests): measure every test, delete slow low-value ones, speed up the rest

*Brainstorm plan test-diet*

- A full test run costs about half the CPU time: 848 s instead of 1686 s over the four suites. Python takes 53 s instead of 93 s, the frontend 43 s instead of 79 s, genai-host 4 s instead of 13 s and the packages 75 s instead of 141 s. Part of the gain in Python and the packages may come from a quieter machine during the second run.
- `factory/gates.sh --times` shows for all four test suites which tests and test files take longest, from the last full run and without running tests again; `--times <run>` shows an earlier run.

## fix: resolve the conflict of master merged into machine-budget

*Brainstorm plan machine-budget*

- fix: resolve the conflict of master merged into machine-budget
- fix: the open minor findings of plan machine-budget

## feat(factory): share the machine's cores between all heavy commands

*Brainstorm plan machine-budget*

- `~/.pi/agent/factory/machine.yaml` (optional) sets the budget: `cores`, `reserved` (4), `suiteCores` (8), `suites` (2); a change acts on the next booking.
- `factory slot [--use check|suite|probe|measurement] -- <command>` books cores from the budget; default use `probe`; `--use` counts only as the first argument.
- A task or wave that waits for a heavy command shows "waits for cores" instead of a test or gates slot.
- Browsers of agents run with at most 2 cores each and 8 together, and count against the budget.

## feat(factory): record what each agent, command and wave costs the machine

*Brainstorm plan machine-budget*

- `factory insights` answers per machine what commands and agents used (CPU time, cores used, core wait, peak memory, peak processes), the stalled shares and memory pressure over time and the recorder's own CPU time; `from` and `to` bound that section
- `insights` and the plan report show per task where its time went (queued, model, tools, tests, review) and its rounds with cause, CPU time and the cost of discarded work
- While the factory works one small background sampler runs per machine (a sample every 10 s) and ends by itself 5 minutes after the last work, also while the tool server stays up
- Factory runners now run in `factory-agents.slice` and measured commands in `factory-heavy.slice`; their parent `factory.slice` has CPU weight 20, so the whole factory yields a busy CPU to your own programs (weight 100)
- Measured commands need `setsid` and `tail` on PATH beside `systemd-run`; without them or without a user manager a command runs as before and its figures read as unknown

## feat(factory): let orchestrators, architects, scouts and reviewers work without taking a coder's slot

*Brainstorm plan machine-budget*

- Orchestrators, architects, scouts and reviewers no longer take one of the coders' pi-slots; they work in bare reading folders with their own cap (FACTORY_READING_FOLDERS, else by memory: 60 on this machine).
- A wave under review holds no pi-slot while its reviewer works; it takes one again for the full suite.
- `factory insights` shows per role how long launches waited for their folder and whether the reading pool reached its cap.

## feat(factory): one graph view where plans open into their waves and tasks

*Brainstorm plan plan-graph*

- Factory > Plans has a Tree | Graph switch beside Local | Global. Graph is shown first and the choice is remembered on the device; Tree is the list as before.
- In Graph, plans run from left to right by what waits for what; a plan opens in place into its waves and a wave into its tasks. Select a card to light its whole chain and see what it waits for and why.
- From a plan's card you can approve it, withdraw the approval, and add or remove what it waits for while it has not started.
- Landed and cancelled plans are folded away in Graph once no waiting plan links to them; one control brings them back.

## feat(factory): plans wait for other plans and start by themselves

*Brainstorm plan plan-graph*

- Approving a plan now means: start when its turn comes. Give a plan record `after` lines such as `plan-12: both change the wave runner`; it starts by itself once those plans have landed, also with no chat open
- Links and approval of a plan can be changed until it starts; afterwards both are history and a change is refused
- The factory's plan and wave cards say per plan what it waits for, or why it is stuck

## fix: resolve the conflict of master merged into chat-workspaces

*Brainstorm plan chat-workspaces*

- fix: resolve the conflict of master merged into chat-workspaces

## feat(workspaces): answer questions during and after a merge without a new worktree

*Brainstorm plan chat-workspaces*

- You can go on writing while a merge runs: the agent answers from the main checkout, can read but not change it, and the merge goes on. Try it: click Merge now, then ask a question
- After a merge a question no longer opens a worktree or takes a slot. Ask for a change and the agent opens a worktree by itself and goes on there
- The composer row and the phone's thread page show "Read-only" or "Worktree" for a session with a workspace; the branch icon's popover says what your next message does
- `!` commands during and after a merge run in the main checkout and cannot change it

## fix(workspaces): never merge or delete a central worktree while an agent works in it

*Brainstorm plan chat-workspaces*

- A merge (Review, fix & merge or Merge now) waits while a fork or side question of the chat still works, starts by itself afterwards, and the workspace popover names the sessions it waits for. Try it: fork a chat, give the fork a long task, press Merge now in the first chat.
- Archiving or deleting a chat is refused with the names of the sessions while a fork or side question still works in its worktree; if only the chat itself works, its turn is stopped first.

## feat(threads): hold unread messages in the engine, show live progress

*Interactive session*

- Messages you send while an agent works now wait in one list that survives a reload and shows on every device. You can edit or remove each one, or send a follow-up right away.
- Several steering messages reach the agent together as one message at its next step.
- You see what the agent is doing: a status line with retries and compaction, the last lines of a running command, tool arguments while they are written, and smoother text.
- Edit diffs show up in threads again, and a thread waiting for a secret shows as waiting in the list.
- Runs an agent starts by itself show as running and can be stopped, and a thread whose connection breaks off recovers by itself.

<details><summary>What changed</summary>

- Chat models no longer get their earlier reasoning sent back.
- The Pi engine holds waiting messages itself and hands steering to Pi between two steps. They are kept in memory, so a crash of the Pi service loses them.
- A scheduled merge waits for queued messages too, and is called off when the latest turn was stopped or failed.
- Live activity and tool output are events that are never stored.
- The engine protocol is now version 5, so the running Pi service is replaced once no session is running.
- Stopping an agent declines the secrets it asked for.
- On the phone, images of a waiting message are dropped when it goes back into the draft, and a note says so.

</details>

## feat(repo-map): explore the codebase during the check, across modules and with judges

*Brainstorm plan repo-map-check*

- `repo-map populate <name> --explore <run name>` checks the map, collects findings about bugs, security, performance and structure, follows whole workflows, looks for parts to decouple, has judges settle every finding and ends with the report to plan waves from. Run the same command again to continue an aborted run.
- Trial on a few paths: add `--path <path>`. One pass alone: `--only check`, `--only workflows`, `--only decoupling` or `--only judge`, each with the same `--explore <run name>`.
- `memory-store exploration report <repository>/explorations/<run name>` prints the report again. Proposals to decouple stand in their own section, together per boundary, each with its rank; map errors have a section too.

## feat(repo-map): check every note against the source before it counts as done

*Brainstorm plan repo-map-check*

- `repo-map populate` now also has a second agent check notes and overviews against the source and correct them. Try it on a few pages with `repo-map populate <name> --only check --page <directory> --page <file>`, on a whole area with `--path <directory>`, and add `--dry-run` to see what would be checked.
- The populate report lists the pages checked, each correction with its kind of error, wrong docstrings, comments or README lines (listed, not changed) and the pages left unchecked with the reason.

## perf(factory): run up to 40 slots on machines with 48 GB or more

*Direct commit*

- Machines with 48 GB of memory or more run up to 40 agent slots

## fix(factory): start new waves and tasks on the current release, also from an old chat

*Brainstorm plan chat-fixes*

- A wave, task or approved plan started or retried from a long-open chat now runs on the current factory release; no /reload and no repeat by hand is needed. To try it: keep a chat open over a promotion, then start a task from it
- When the current release cannot start or retry a wave or task, the call fails with an error naming the release and the cause, instead of a wave that stands still without a word

## fix(chat): keep a message and its images when sending fails or a command is used

*Brainstorm plan chat-fixes*

- If a new session cannot be created or its first message cannot be sent, the message stands in the composer again with its images and the error above it; sending again retries it.
- Images attached to a skill or prompt command and to /btw now reach the agent; a /btw question that cannot be delivered comes back into the composer instead of standing as failed in the side panel. /compact, shell commands (!) and extension commands take no images: a notice says so and the message stays in the composer. Try it: attach an image, type /compact and send.

## fix: resolve the conflict of master merged into perf-storage

*Brainstorm plan perf-storage*

- fix: resolve the conflict of master merged into perf-storage
- fix(tests): make the merged Notices helper take a FactoryChanges again

## fix: resolve the conflict of master merged into perf-storage

*Brainstorm plan perf-storage*

- fix: resolve the conflict of master merged into perf-storage

## perf(gates): run the test suites and the release check in less time

*Brainstorm plan perf-storage*

- factory/gates.sh runs the tests of the packages and genai-host in about half the time (687 s before, 308 to 392 s after, on a busy machine). Try it with `factory/gates.sh packages genai-host`
- factory/gates.sh runs its PostgreSQL tests in a throwaway Docker container of its own instead of on the development server. Without Docker or the postgres image of compose.yaml they are skipped, and the run says so. Try it with `factory/gates.sh python`
- A deploy that promotes a new factory release holds the deploy lock for about a third of the time its scenarios took before (171 s against 491 s, measured on a busy machine)
- Stopping an agent at the moment something is reported into its session, such as a finished background process, now reliably stops it: the agent no longer starts a new turn by itself

## perf(storage): stop rewriting and re-reading whole documents

*Brainstorm plan perf-storage*

- Drawing on a large canvas and renaming a document or project respond faster, and strokes and chat saves wait less while a document is moved. Try it: draw on the largest canvas, rename a note that other notes link to.
- The canvas editor no longer uploads a rendered image of the canvas, about 1 MB each time, that nothing read.
- Images and PDFs in chats that did not change are not downloaded again when you open the chat again.
- Notes with wiki links that lead nowhere open several times faster. Links to files the file tree hides (git-ignored files, LaTeX build output, linked git worktrees) no longer resolve, unless the file lies in the note's own folder.
- The project dropdown of an empty chat opens without reading all mounted files, and the file picker lists a file under two nested mounts once.
- A PDF you delete or replace while it waits for text extraction, or while it is being extracted, no longer leaves its old text behind.

## perf(repo-map): read only the part of the map a caller needs

*Brainstorm plan perf-storage*

- An open map explorer shows a change after about 10 seconds instead of about 5, and hardly uses the processor while nothing changes. To try it: open a repository in the explorer, edit a file and wait

## chore(factory): run architects on Fable via the huge tier

*Interactive session*

- Factory architects now run on Fable. Coders, reviewers and scouts stay on Opus.

<details><summary>What changed</summary>

- `factory.yaml`: the tier `huge` is Fable and the architect role uses it. Orchestrators whose goal names no path of the map use the same tier.

</details>

## perf(threads): thread lists, usage and terminals without repeated full reads

*Brainstorm plan perf-core*

- The usage dashboard of a preview shows the copied numbers, or none in a review preview, until someone presses refresh there; development and production refresh as before
- A program that prints faster than the browser can show it is slowed down instead of filling the backend's memory (3 s of `yes` with a slow reader: 26 MB instead of 971 MB). Try `yes` in the terminal and stop it with Ctrl+C: the prompt was back after 0.3 s
- The cost beside the composer appears without the long wait on the first look at a long thread after a backend restart. The scouts measured 7.9 s before on a thread with 194 turns; the new engine call took 0.26 s on another thread with 101 turns, where the old way took 4.2 s
- The session list in development no longer opens about 3,900 old session files per call. That part now takes about 3 ms instead of 81 to 86 ms, and reading the files on the first list after a restart takes about 10 ms instead of seconds (measured with a warm disk cache, not over the whole request). Production has no imported sessions and gains nothing from this part

## perf(factory-feed): read factory state only when it changed

*Brainstorm plan perf-core*

- The Diff and Preview of a factory task work again: open a task on the factory board and click either.
- Factory lists, the Factory panel and workspace states in tabs you are not looking at no longer refresh in the background; they refresh when you open them.

## perf(engine): list, look up and search sessions without rebuilding everything

*Brainstorm plan perf-core*

- A thread that waits for your answer to a dialog shows as waiting in the thread lists instead of running. To try it: let an agent ask you something and look at the list
- Restarting genai-host no longer ends running agent turns, because only the engine's keeper starts the engine
- A pending merge whose turn failed or was interrupted is called off once the thread is idle, no longer while a later turn still runs

## perf(factory): let merges into different branches run side by side

*Brainstorm plan perf-core*

- Merges into different branches run side by side, so a wave's tasks no longer wait for the test runs of another wave. It takes effect once the factory release with this change is promoted.

## perf(factory): read and parse only the records an answer needs

*Brainstorm plan perf-core*

- The factory panel above the supervisor's editor should no longer slow down typing while agents work (CPU use of a live session was not measured). To try it: promote the factory release, start a new Pi session, then type while a task runs

## feat(memory-store): exploration plugin where many agents record and judge findings

*Brainstorm plan exploration*

- Agents can collect findings about a repository in one shared place and judge them: `memory-store exploration start|add|list|judge|report <exploration>`, or the generated finder and judge tools from `memory-store/exploration`. Try `memory-store exploration report <exploration>` for the ranked Markdown report

## perf(chat): stream answers without parsing them again on every frame

*Brainstorm plan perf-frontend*

- While an answer streams, long lists, tables and formulas load the machine much less, and the answer no longer flashes or loses a text selection when it ends. Try it: ask for a list of 30 items with formulas
- All reasoning of an answer sits under Reasoning, also after a tool call, and a collapsed answer always previews its answer text. The reasoning icon pulses only while the model is still thinking, no longer until the whole answer ends
- A mermaid diagram shows its source while it streams and is drawn once the text rests. A markmap stays empty or keeps its last drawing until then
- Relative links and images in chats, such as notes.md or images/a.png, show as blocked again. Since the library update of 2026-12-24 they had been let through

## perf(editors): open files, canvases, diffs and PDFs without needless work

*Brainstorm plan perf-frontend*

- Text files such as shell scripts open without waiting for a link search, and a Markdown preview shows the new text after a save or a change on disk.
- A diff with very many changed files opens much faster: open the diff of a folder with hundreds of changes.
- A PDF whose text extraction fails says so in the PDF view and is no longer tried again every 5 seconds.
- In architecture diagrams selecting a card no longer recalculates the connections, and during a drag only the connections of the dragged cards move; all others settle on release.
- Typing in the file picker responds faster on large folders, from the second key of a search on.

## perf(workbench): switch tabs and move the sidebar without re-rendering the shell

*Brainstorm plan perf-frontend*

- The ocean background stands still while the window is not focused and moves again once it is
- After a reload, only the tab in front loads; every other restored tab loads when you open it or preview it with Space
- The browser tab icon is now the small app icon that the phone version already uses

## perf(threads-ui): keep settled turns still while an agent works

*Brainstorm plan perf-frontend*

- Long agent threads open faster and stay smooth while an agent works: only the turn being written is drawn again. 100 streamed updates took about 0.6 s instead of 1.6 s in the test measurement. To try it, open a long session and send a prompt
- The cost and cached share beside the composer update as soon as a turn ends, without loading the thread again

## feat(factory): show the repo map explorer in the Docs view

*Interactive session*

- The factory's **Docs** view has a third choice, **Explorer**: browse the repo map of the session's repository as a tree, a canvas and one page per file, also in a new tab. Only logins with host access can open it.
- Scouts and factory waves started from a chat no longer fail because of a missing Pi extension.
- The agent's browser also starts in worktree previews.

<details><summary>What changed</summary>

- The backend serves the explorer read-only under `/api/repo-map/explorer/`, with the same access check as the factory; `REPO_MAP_EXPLORER_URL` sets another address.
- The factory looks for installed Pi extensions beside the user's factory folder instead of in the session's launch folder.
- genai-host starts the browser and the terminal in a systemd scope only where the user manager can be reached.

</details>

## feat: park idle workspaces and run a wave's suite after its review

*Interactive session*

- Chats unused for 1 hour give their slot back; your next message brings them back
- After a merge the agent reports without taking a slot, and gets a new worktree only when it has more files to change
- You can resume a merge you held while its review is still running
- The factory runs up to 30 slots on this machine, and its agents yield CPU time to the app
- Waves are reviewed before the full test suite, and queued coders show as waiting instead of done

<details><summary>What changed</summary>

- `review_fix_merge` takes `new_worktree` (default false); new tool `resume_merge`
- Orchestrators go to the front of the slot queue
- Coders and chats are told to test only what they change
- A message or review click no longer starts a turn in a folder that is being parked
- `workspaces.get` and `workspaces.release` no longer publish `releasedTip`

</details>

## fix(factory): wait for a busy git lock when a slot is prepared

*Factory task*

## fix(workspaces): refuse renaming a session's branch from a live preview

*Factory task*

## fix(preview): give preview backends a small database pool

*Factory task*

## fix(factory): keep stale map notes from using up a task's rounds

*Factory task*

## fix(backend): block cross-site preview access and stale PDF text

*Interactive session*

- Previews are protected: other websites can no longer send requests to a preview or open its terminal.
- Uploading a different PDF under a name that already exists now uses the new file's text, not the old one's.
- Every file of the repository now has a description in the repository map, and both overview documents are corrected against the code.

<details><summary>What changed</summary>

- The preview gate accepts requests and WebSockets only from the preview's own origin, and the development login only on a loopback host.
- A changed library PDF drops its cached extraction first, and a parse is stored only while the PDF is still the one it read.
- The factory resolves the link to its home folder, so the scout tool's socket path stays under the Unix limit.
- All factory model tiers of this repository run on Claude Opus 5.6.

</details>

## fix(workspaces): end a follow-up whose failure text holds a NUL character

*Factory task*

## build(frontend): bundle with Turbopack, update react-pdf and mermaid

*Interactive session*

- **Plotly plots show up in notebooks** instead of a line of text
- **Diagrams use Mermaid 13:** flowchart lines have rounded corners, formulas in labels still work
- **PDFs use a newer engine** (pdf.js 6), including its decoders for scanned images
- **An approved review stays valid** until the files or the target branch change, so merging again needs no second review
- **Tests hit the database's connection limit less often:** 300 connections instead of 100

<details><summary>What changed</summary>

- Webpack is removed: development and production build with Turbopack and the Rust React compiler
- `react-pdf` 9 to 11, `pdfjs-dist` 4 to 6, `mermaid` 11 to 13 with `@mermaid-js/plugin-math`
- pdf.js' WebAssembly decoders are copied to `public/pdfjs-wasm`
- `max_connections=300` in `compose.yaml`: the production database restarts with the deploy

</details>

## feat(workspaces): wake the agent after a merge to go on or report

*Interactive session*

- A task you want merged in several steps now runs through by itself: after each merge the agent goes on with the next step in a fresh workspace
- After the last merge the agent sends you a summary of the whole session
- Send a message after a merge to take over: it replaces the agent's planned next step
- If the agent cannot go on after a merge, or the merge fails for a reason it cannot fix, a notice in the thread tells you why

<details><summary>What changed</summary>

- `review_fix_merge` has a new required input `after_merge`; the review route accepts it as `afterMerge`, empty by default
- Thread follow-ups have a new kind `continue`, which outlives the move to the fresh workspace

</details>

## feat(workspaces): messages delay a pending merge, hold_merge stops it

*Interactive session*

- Writing to the agent before a merge starts no longer cancels it: the merge waits until the agent has answered
- If you object to the merge or ask for a change, the agent puts it on hold. It then merges only when you ask again
- This also works while a review runs or a failed merge is being fixed
- A question between reviews no longer resets the limit of three reviews

<details><summary>What changed</summary>

- New agent tool `hold_merge` for the role `coding`, backed by `POST /threads/{thread_id}/workspace/hold`
- Factory waves no longer review the same round twice when a review ends while the next one is being picked
- Processes left behind by agent-factory test runs are ended, also after a killed run
- The agent-factory gates no longer check the README size

</details>

## perf(gates): run a test suite on at most ten workers

*Direct commit*

- Test suites that run side by side no longer overload the machine: each uses at most ten workers, which barely slows a single one

## feat(factory): record a changelog entry for every default-branch merge

*Interactive session*

- Every merge the factory makes on the default branch gets a changelog entry, grouped by day
- The history icon on a repository row opens the changelog in a tab. "Open diff" moved to the row's menu
- `changelog: true` in `factory.yaml` also commits the entries as `CHANGELOG.md`
- An agent whose handoff is missing or invalid is asked again instead of failing the run

<details><summary>What changed</summary>

- `btw` asks an agent using its cached context, without adding to its conversation
- `handoff` gets a structured result from a session, on Pi through `btw`
- A missing entry never blocks a merge

</details>

## feat(factory): review waves once and keep workspaces synced to target

*Interactive session*

- A wave's tasks are no longer reviewed one by one by default: its final review covers them all. `review: true` on a task brings its own review back
- Workspaces stay in sync with the branch they merge into, also while they rest
- A sync conflict goes to the agent, which resolves it
- Waves merge faster: a task runs only the test files it changed, and the full suite runs once before the wave lands

<details><summary>What changed</summary>

- The backend checks target branches every 30 seconds and reports those that moved (`workspaces.targetMoved`)
- Files never change under a running tool, because the session syncs between steps
- Callers that need the same commit checked share one run

</details>

## fix(mineru): skip exit handlers that crash after a complete parse

*Interactive session*

- A PDF that was parsed completely no longer fails because the graphics driver crashes on exit

## refactor(genai-host): rename pi-host and parse PDFs with MinerU 4

*Interactive session*

- PDFs are parsed with MinerU 4. The first extraction downloads about 2 GB of models
- Extracted images are numbered in reading order, and only those the text shows are kept
- A failed parse reports the end of MinerU's output
- pi-host is now called genai-host

<details><summary>What changed</summary>

- Settings are renamed without a fallback: `PI_HOST_*` is now `GENAI_HOST_*`, `GIGACHAD_PI_HOST` is now `GIGACHAD_GENAI_HOST`
- Deploying moves existing hosts over. A running development stack needs one manual restart
- A remote MinerU server must run the same version as the client

</details>

## feat(skills): call the user's skill library with `/skill:<name>`

*Interactive session*

- Call any skill from your library with `/skill:<name>`, in every thread
- The `/` menu of the composer lists them
- A skill costs no context until you call it
- Sessions that open with a skill are titled by your request

<details><summary>What changed</summary>

- The library is read from `~/.os/chezmoi/dot_agents/skills` at every call

</details>

# 2026-12-23

## perf(dev): make the development stack start, stop and restart faster

*Interactive session*

- The development stack starts, stops and restarts faster

<details><summary>What changed</summary>

- The React compiler runs inside Turbopack: a third of the memory and half the CPU of a cold start
- The development PostgreSQL keeps running when the backend stops
- pi-host picks up landed commits within about 2 s

</details>

## feat(workspaces): review and merge on request, from a picked branch

*Interactive session*

- "Review, fix & merge" has the work reviewed, lets the agent fix the findings and merges it once approved
- "Merge now" skips the review and the gates
- You can also ask the agent for either one in the chat
- After three reviews it waits for you
- A new thread can pick the branch it starts from and merges into

<details><summary>What changed</summary>

- New tools for coding agents: `review_fix_merge` and `merge_now`
- Only merges into the default branch are pushed and run `hooks.after_land`

</details>

## feat(agent-factory): warm app slots agents claim to test their changes

*Interactive session*

- Coders, reviewers and orchestrators can test their changes in a running app, uncommitted ones included
- Most apps are ready without a cold start, and each agent gets fresh data
- Unused apps are frozen after 5 minutes and stopped after 30

<details><summary>What changed</summary>

- New `app` tool: list, claim, refresh, release
- Apps are declared in `factory.yaml` under `preview.apps`

</details>

## feat(factory): hold handoffs until a decision nears; add session inbox

*Interactive session*

- The sidebar has an inbox of sessions that changed within the last hour or wait for you, each with an archive button
- Factory waves cost less: the orchestrator reads finished work in batches instead of waking for each handoff
- Your messages and contract changes still wake it at once

<details><summary>What changed</summary>

- A handoff waits at most 10 minutes
- All turns of an orchestrator use one thinking level, which keeps the prompt cache

</details>

## feat(threads): hold and repeat messages an outdated engine refuses

*Interactive session*

- A message sent while a service is outdated or unreachable is held and sent again by itself
- The thread shows why the message waits, and "Take back" returns it to the draft
- Reloading the page loses held messages

<details><summary>What changed</summary>

- New engine error `outdated` (HTTP 503), separate from "unreachable"
- The development pi-host restarts after a commit that changes its code

</details>

## feat(plugins): add project plugins with pages and agent actions

*Interactive session*

- Projects can have plugins: pages such as dashboards, tables and small tools, opened from the sidebar in tabs
- A page updates live when its data or code changes
- The project's agents can use a plugin's actions too, and the `gigachad-plugin` skill teaches them to build one

```mermaid
flowchart LR
  Page[Plugin page] --> Server[server.py]
  Agent[Project's agents] --> Server
  Server --> Data[Project files and code]
```

<details><summary>What changed</summary>

- Plugins live in `~/.config/gigachad/plugins/<project>/<plugin>/`
- Each `server.py` runs as its own process, starts on demand and stops after 10 idle minutes
- Only users with host access can use plugins, because their code runs with your rights

</details>

## feat(threads): continue sessions after merge and add repo-map populate

*Interactive session*

- You can keep chatting after a merge: the next message opens a fresh workspace and the conversation goes on
- Workspaces no longer expire by age. Only a merge, or archiving or deleting the thread, ends one
- `repo-map populate` fills in missing or outdated descriptions of files and directories

## feat: agents show files of their working directory in the panel

*Direct commit*

- Agents can open a file from their working directory in the panel: images, PDFs, HTML, Markdown and text
- The tab follows the file, so later changes show up by themselves

<details><summary>What changed</summary>

- New tool `show_preview`, which refuses files outside the working directory

</details>

## feat: a widget's script errors reach the agent with the next message

*Direct commit*

- When a widget's script fails, the agent learns of the error with your next message

<details><summary>What changed</summary>

- At most three errors per version are passed on

</details>

## feat: the Agent tab pauses while the agent is quiet, shows activity and the pages it has open

*Direct commit*

- The Agent tab lists the pages the agent has open in its browser
- A dot on the tab shows when the agent is acting
- The live picture pauses while the agent is quiet

## feat: agents show widgets in the thread's file panel

*Direct commit*

- Agents can show you small interactive pages, such as charts or mock-ups, in the file panel beside the chat
- An agent can edit a page it has shown, and every version is kept

<details><summary>What changed</summary>

- New tool `show_widget`, for pages of up to 512 KiB
- Pages run isolated, without access to the app

</details>

## perf: a session merge runs only the affected checks, the full suite runs after it

*Brainstorm plan session-review*

- Merging a session is faster: only the checks its changes affect run before it
- The full test suite runs afterwards in the background. If it fails, the branch icon turns red and the factory starts a fix task
- A failed run ends with the command that repeats only what failed
- Lint problems a tool can repair are repaired automatically

## fix(factory): a preview starts no background work of the real factory

*Factory task*

- A preview no longer starts background work in the real factory. It only answers from what is recorded
- Work you start from a preview yourself, such as a task or a merge, still runs

## refactor: completions get their own bridge package with a Pi and an OMP adapter

*Brainstorm plan completion-bridge*

- Internal restructuring: chat completions behave as before

<details><summary>What changed</summary>

- The new package `completion-bridge` holds completions, with one adapter for Pi and one for OMP
- pi-host serves completions through it, and one conformance suite tests the adapters

</details>

## feat: session reviews get a brief, findings and failed merges go to the agent, commit names come from the chat

*Brainstorm plan session-review*

- A session's reviewer gets a brief from the agent: what you wanted and which choices were deliberate
- One click sends the findings back to the agent
- A merge stopped by gates or a conflict goes to the agent and is tried again, at most twice
- A commit message you agree on in the chat is the one that lands
- Reviewers also check maintainability, architecture and efficiency

## feat: drop learn mode; add in-place markdown editing and turn rail

*Interactive session*

- Edit rendered Markdown in place, by block or table cell
- Documents have an outline, links between headings and sortable tables
- A turn rail replaces the scrollbar in chats: hover to preview a turn, click to jump to it
- Learn mode is gone
- A question no longer offers copy or delete-turn, only edit

<details><summary>What changed</summary>

- The LearnHarness integration is removed, but old units and data stay on existing hosts: `.docs/deployment.md` has the one-time cleanup
- Markdown rendering moved from `packages/chat-ui` into the app

</details>

## feat: live previews run on a copy of the dev database and the model the user picks

*Brainstorm plan live-preview-real-data*

- A live preview starts on a fresh copy of the development database, so you test with real data
- It runs on the model you picked
- Your real threads are read-only there: a preview changes only threads it created
- The preview of an ended workspace is removed by itself

| In a preview | What it is |
|---|---|
| Database | Copy |
| Mounted files and factory actions | **Real** |
| Old uploads | Shown as missing |

## fix(frontend): session picker loads fewer previews and shows failures

*Factory task*

- The session picker loads previews only for the highlighted row and its neighbors, once the highlight rests
- A list or preview that fails to load shows the failure instead of looking empty

## fix(harness-bridge): cache parsed session files in the Pi engine

*Factory task*

- Stored sessions are read faster: an unchanged session file is not parsed again, and a grown one only from where it grew

<details><summary>What changed</summary>

- All of the Pi engine's read paths share one cache of parsed session files, checked by inode, size and change time

</details>

## feat(threads): add workspace diff and branch rename to composer row

*Interactive session*

- A branch icon in the composer row holds the workspace's state, Diff, Review and Merge
- The new Diff panel shows all workspace changes, uncommitted ones included. Line comments go to the thread as one review
- Double-click the branch name to rename the branch
- The workspace preview has a reload button
- Images in Pi transcripts load again when their ID contains a `/`

## refactor(harness-bridge): Pi adapter and conformance cleanup after t3 is gone

*Brainstorm plan quality-harness-bridge*

- Internal cleanup of harness-bridge after the t3 removal, with no new behavior intended

<details><summary>What changed</summary>

- The conformance suites share their helpers, and the Pi adapter defines its value helpers once
- Unused exports and imports are removed

</details>

## perf(factory): parallel task reviews, a faster orchestrator start and no separate minors waves

*Brainstorm plan factory-throughput*

- A wave's tasks are reviewed at the same time, each in its own reviewer run
- The UI check runs once per wave, in its final review
- Minor findings are fixed by tasks inside the plan's waves instead of in separate waves
- The orchestrator starts faster: it runs on the `big` model tier, and on `huge` only when the wave's goal names no files

## refactor: gigachad backend, pi-host and frontend duplicates and leftovers

*Brainstorm plan quality-gigachad*

- Internal cleanup of the backend, pi-host and frontend, with no new behavior intended

<details><summary>What changed</summary>

- One shared helper each for error texts, resize handles, loaded resources and atomic file writes
- `config.state_dir()` is the one home of the state directory
- Dead Pi tab code, unused exports and dependencies, and retired deploy code are removed

</details>

## fix(factory): an orchestrator answers a coder's question with tasks.message; escalation by task state, not reply text

*Brainstorm plan orchestrator-answers*

- A wave's orchestrator answers a coder's question directly, with `tasks.message`
- A question it leaves open goes to the supervisor. The task's state decides that, not the wording of a reply
- The questions view shows the answer that was sent

## refactor: one lock queue, one plugin seam, factory duplicates removed

*Brainstorm plan quality-factory-memory-store*

- Internal cleanup of the factory and memory store, with no new behavior intended

<details><summary>What changed</summary>

- Memory-store plugins reach the core through one plugin kit
- `withLock` queues callers of its own process
- Messages to a task are routed by its state in one place, and worktrees are removed through one function
- Finished one-time scripts, dead functions and repeated constants are removed

</details>

## refactor: delete everything t3-only

*Brainstorm plan retire-t3*

- The old t3 engine is gone: its adapter, service, launcher and docs
- Importing session files is gone with it, since only t3 offered it

<details><summary>What changed</summary>

- About 67,000 lines removed
- `Engine` in harness-bridge lost the capabilities only t3 provided

</details>

## feat(engine): gigachad runs on the Pi engine only, existing threads moved over

*Brainstorm plan retire-t3*

- Every thread now runs on the Pi engine, the only engine left
- Existing threads were moved over; one that could not move stays readable as a frozen thread
- A stored Claude harness model choice carries over to Pi

<details><summary>What changed</summary>

- Factory agents run as threads of the same Pi engine
- The Pi engine service always runs, and one instance serves development and production

</details>
