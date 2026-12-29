# `src/frontend/features/pi/FactoryNotices.tsx`

Shows the agent factory's `factory-notice` messages in a transcript, as a factory event card or as plain text.

The factory sends such a message as not displayed, so without this renderer the transcript would show nothing of it. A factory notice that reaches a thread as injected context through the factory's tool server is drawn elsewhere.

Consumes:
- The `factory-notice` custom message; its details can carry a card

Provides:
- A transcript renderer for that message, registered as a side effect of importing the file

Invariants:
- A notice with neither a card nor text goes to the next renderer

Facts:
- The file's header calls these the notices of older sessions, but the factory's Pi extension still has code that sends them (`packages/agent-factory/src/pi/session-messages.ts`, `supervisor-session.ts`)
- The text-only form shows the first line as title without its `factory:` prefix, the rest on demand
- The file exports nothing: dropping its import silently removes the rendering
- The factory's `factory-sync` messages never reach it: `lib/client/state/transcript.ts` turns them into injected context

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
