# `packages/agent-factory/VIEWS.md`

Specifies how factory events and progress are shown: to programs as JSON, to agents as text, to people as cards.

Every factory event has one structured card, from which the text for an agent and the drawing for a person are both made, so the two never disagree. This document fixes the shape of that card, what each kind of notice says, and how the wave tree and agents table in the terminal are built. Surfaces outside the factory, such as gigachad-bot, render the same cards.

Consumes:
- The view builders under `src/views/` and the terminal drawing under `src/pi/`, whose behaviour it describes

Provides:
- The card format a renderer in another repository builds against
- The rules of the agent's text: only what the next decision needs, then the actions valid now; never a path, timestamp or session id
- The meaning of the cost and time figures in the header and in the agents section
- The grouping rules of the tree: work in progress, plans, history

Invariants:
- A surface renders the card and never parses the agent's text
- No card field is undefined and no list empty, so a card survives JSON unchanged
- The terminal widget and the waves listing of a session use one tree assembly, so both show the same tree for the same state on disk

Facts:
- A renderer has to ignore card fields it does not know
- A card's cost is in cents, while the cost of a specification on a plan card is in unrounded dollars
- The session cost in the header covers the session's whole history, not just the listed time window
- Blocked-task notices with the same cause are held for a time window and arrive as one notice
- An agent or ended wave of unknown usage is left out of every number and listed separately as unknown
- Failed calls that only probed (a missing file, a command exiting 1 without output) are counted apart from failures

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
