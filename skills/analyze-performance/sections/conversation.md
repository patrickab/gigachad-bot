# Opening, scrolling and streaming a conversation

**Look at**
- `browser.interaction`: `open_session.first` and `.complete`, `return_session.shown`, `open_chat.*`, `switch_tab.shown`. Compare within one size class: long sessions are the slow ones
- `browser.frames` (`stream`, `scroll`), `browser.long_frame` with the script to blame, `browser.slow_input`, `browser.memory`
- `http.request` `GET /api/threads/{thread_id}/items`: the transcript, which decides when a session shows

**Benchmarks**: `perf.bench.open_session` for the server's part, `perf.bench.page` for what the page shows (`browser.*` records)

**Code**

| Part | File (under `src/frontend/`) |
|---|---|
| Reads, sessions kept after closing | `lib/client/state/liveThread.ts` |
| State from events | `lib/client/state/transcript.ts` |
| Turns, scrolling | `features/pi/ThreadTranscript.tsx`, `features/conversation/ConversationColumn.tsx` |
| Pace of streamed text | `hooks/useSmoothText.ts` (sessions), `features/chat/tokenPacer.ts` (chats) |
| Animated background | `features/ambient/AmbientBackdrop.tsx` |

**Baselines** (2026-12-26 and 27)
- Session of 2,513 items: newest page 80 KB, whole transcript 998 KB, compressed
- State update per batch of events: under 1 ms at 9,500 items

**Known, so do not find it again**
- The newest page loads first and the rest about 1 s later, on purpose: the user wants to scroll without waiting. Do not remove the second read to save bytes
- The last 4 closed sessions stay subscribed for 10 min. `return_session` measures that path, `open_session` the cold one
- Showing the transcript before checkpoints, pending messages and context usage gains nothing: about 5 ms each

**Pitfalls**
- Agents' browsers and previews draw a still background, so they do not show what the animated one costs
- A headless browser says little about a laptop's graphics: judge smoothness by production records per `device`
