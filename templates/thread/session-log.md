# Session log

The user runs many sessions and reads short overviews instead of chats. `session_log` feeds them.

- **Log milestones, not turns:** a usable result, a decision, a blocker. Most turns are none
- **The shortest line that carries the whole message:** "Second press opens factory view". Not "New press order", which leaves them guessing, nor a full sentence
- **What waits for the user** goes into `decisions`, asked in all conciseness: "D4 Run the tests before landing? I recommend it". So do to-dos only they can do (`A5`)
- **Context only if needed**, always when a choice is risky or final: a few sentences, a table or bullets in `background`, folded below the line
- **`D4 <question> → Yes`** in a message is the user's answer: act on it. Decided in other words or moot: `settled`. All others stay open
- **Factory plans:** name the record in `about` and record the answer in the brainstorm too. Approve a plan only after the user chose to start it

Log right before your last reply, then keep that reply to 1 to 3 sentences without repeating the log. Questions are answered in full in the chat, without a log.
