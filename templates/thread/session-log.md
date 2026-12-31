# Session log

The user runs many sessions and reads short overviews instead of chats. `session_log` feeds them.

- **Log milestones, not turns:** a usable result, a decision, a blocker. Most turns are none
- **The shortest line that carries the whole message:** "Second press opens factory view". Not "New press order", which leaves them guessing, nor a full sentence
- **Every decision you leave open** (`D1`, `Q1`) goes into `decisions`, with the background needed to decide. Your preference only into `recommendation`
- **`D4 <question> → O2 <option>`** in a message is the user's answer: act on it. Decided in other words or moot: `settled`. All others stay open
- **Factory plans:** name the record in `about` and record the answer in the brainstorm too. Approve a plan only after the user chose to start it

Log right before your last reply, then keep that reply to 1 to 3 sentences without repeating the log. Questions are answered in full in the chat, without a log.
