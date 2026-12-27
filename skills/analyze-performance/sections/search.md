# Pickers and search

**Look at**
- `browser.interaction`: `picker_<kind>.shown` and `.preview`, `search_<kind>.results`. Kinds: `sessions`, `chats`, `files`, `documents`, `tabs`, `visuals`
- `search`: the phases of a search over sessions. `list` finds the sessions, `scan` runs ripgrep, `parse` reads the files with a hit. Their `detail` counts sessions, files and matches
- `http.request`: `GET /api/threads/search`

**Benchmark**: `perf.bench.search`. Look at its line "a word searched in N sessions" first: over localhost N is a handful, which says nothing about the user's thousands. Judge those by the `search` records of production

**Code**

| Part | File |
|---|---|
| Search over sessions | `packages/harness-bridge/src/pi/service/search.ts` |
| Picker, rows, preview | `src/frontend/components/ui/CommandPicker.tsx`, `src/frontend/features/pi/PiSessionPicker.tsx` |
| Search over chats | `src/lib/content/chat_store.py` |
| File lists and file search | `src/lib/host_files/file_walk.py`, `file_search.py` |

**Baselines** (2026-12-26)
- 4,955 sessions, 3 GB: "debounce" 0.33 s, no hit 0.37 s, a very common word about 0.5 s at first and 0.14-0.21 s while typing on
- Session picker visible after 1-7 ms, first preview text after 199 ms (development build)

**Ruled out by measurement**
- Rust: session search already runs ripgrep, and reading files is a matter of parsing fewer of them. A native directory walk pays off only at hundreds of thousands of files (3.5-6.4 s at 309,000)
- A prefilter for chat search: it takes 2-4 ms

**Pitfalls**
- The first search of a word parses files, later ones find their texts in memory: compare first with first
- `parse` runs on the engine's one thread: check `loop.stall` `pi-service` for the same time, since a stall delays every running session
