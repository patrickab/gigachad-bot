# `src/frontend/features/pi/FactoryNotices.tsx`

Shows the agent factory's notices in a session's transcript, as a factory event card or as plain text.

The factory sends a notice into the session its work belongs to when something happens to it, for example the one that started a task or declared a wave. It sends the message as not displayed, so without this renderer the transcript would show nothing of it.

Consumes:
- The `factory-notice` custom message; its details can carry a card and a key

Provides:
- A transcript renderer for that message, registered as a side effect of importing the file

Invariants:
- The notice's key is passed on with the card, since it ties the notice to the decision that answers it
- A notice with neither a card nor text goes to the next renderer

Facts:
- The text-only form serves old transcripts: first line as title without its `factory:` prefix, the rest on demand
- The file exports nothing: dropping its import silently removes the rendering
- The factory's `factory-sync` messages never reach it: `lib/client/state/transcript.ts` turns them into injected context

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/factoryView.tsx`](factoryView.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
