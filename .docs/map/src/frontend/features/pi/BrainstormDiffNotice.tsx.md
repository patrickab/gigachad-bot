# `src/frontend/features/pi/BrainstormDiffNotice.tsx`

Shows in the transcript which brainstorm changes the supervisor agent received at a turn, as a collapsed card.

Consumes:
- The `brainstorm-diff` custom message: its details carry the repository and, per record kind, the last sequence number seen before and the newest one read, equal when nothing was new

Provides:
- A transcript renderer for that message, registered as a side effect of importing the file

Invariants:
- The card names and lists only record kinds whose newest sequence number is above the last one seen
- Malformed details or no advanced range pass the message to the next renderer instead of throwing
- Rows follow the fixed record order of the domain list; record kinds outside it are ignored

Facts:
- The file exports nothing: dropping its import silently removes the card

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/factoryCard.ts`](factoryCard.ts.md)
- [`src/frontend/features/pi/renderers.ts`](renderers.ts.md)
- [`src/frontend/lib/domain/brainstorm.ts`](../../lib/domain/brainstorm.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/ThreadTranscript.tsx`](ThreadTranscript.tsx.md)
