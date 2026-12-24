# `src/frontend/features/pi/SubagentMessages.tsx`

Shows messages from subagents and other sessions in the transcript as folded one-line cards.

Pi's subagent and intercom extensions write into a thread when a child or peer session sends a message or a background run ends. Each becomes a quiet line with sender and first line or status, whose full text opens on demand.

Consumes:
- The intercom_message and subagent-notify custom messages, whose details are read leniently

Provides:
- The rendering of both message types, registered when the module is imported

Facts:
- A message whose sender, text or runs cannot be read falls back to the default rendering
- When an intercom message carries no sender in its details, the sender is parsed from the bold From header of its text

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
