# `packages/agent-factory/VIEWS.md`

Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards.

A notice and the result of an action offered to agents each have one structured card, from which the text for an agent and the drawing for a person are both made, so the two never disagree; an error has a text line and no card. This document fixes the shape of that card, what each kind of notice says, and how the wave tree and agents table in the terminal are built. Surfaces outside the factory, such as gigachad-bot, render the same cards.

Consumes:
- The view builders under `src/views/`, the notices of `src/notify/` and `src/actions/` and the terminal drawing under `src/pi/`, whose behaviour it describes

Provides:
- The card format a renderer in another repository builds against
- What the notices of a pool message and of an ended planner run show, and when the latter needs an answer
- The rules of the agent's text: only what the next decision needs, then the actions valid now; the code shortens UUIDs and hides paths outside the home, but keeps the path in a notice's details line and in `repos.*` answers, and prints timestamps in release and statistics answers
- The meaning of the cost and time figures in the header and in the agents section
- The grouping rules of the tree: work in progress, plans, history
- Which parts `waves.list` answers for a session: among them the agents table, the header's cost and the unknown entries, but not the tree

Invariants:
- A surface renders the card and does not parse the agent's text; gigachad-bot shows a notice without a card (from an old transcript) as its text
- No card field is undefined and no list empty, so a card survives JSON unchanged
- The terminal widget and the waves listing of a session build the agents table and cost with one view model, so both show the same for the same state on disk; the tree is the widget's alone

Facts:
- A renderer has to ignore card fields it does not know
- A card's cost is in cents, while the cost of a specification on a plan card is in unrounded dollars
- The session cost in the header covers the session's whole history, not just the listed time window
- Blocked-task notices with the same cause are held for a time window while another task of the repository is at work, and arrive as one notice
- An agent of unknown usage still counts as an agent but adds nothing to the cost sums; it and an ended wave without a readable record are listed separately as unknown
- Failed calls that only probed (a missing file, a command exiting 1 without output) are counted apart from failures
- It names how a view that shows ended plans closed reads the brainstorm: slim first, then the details by id
- A merged wave's notice holds the orchestrator's summary for the user verbatim, the exception to hiding paths and ids; without a summary it is one line

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
