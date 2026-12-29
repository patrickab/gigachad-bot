# `src/frontend/lib/domain/edgeRoutingWorker.ts`

Web worker that routes diagram connections off the page's main thread, answering each routing request.
Entry: Web worker that routes diagram connections

Consumes:
- `answerRequest` of the libavoid routing module, which does the routing

Provides:
- One posted answer per posted routing request

Facts:
- The header says answers come in request order; the handler keeps no queue of its own, so that order rests on `answerRequest`

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/libavoidRouting.ts`](libavoidRouting.ts.md)
