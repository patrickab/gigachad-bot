# `packages/memory-store/ts/repo_map/visualize/client/wiki.css`

Styles the explorer's page panel: page head, sections, path lists, interface rows and rendered markdown.

Consumes:
- Theme tokens of the page's shared stylesheet and the `--state-color` that state classes set
- Class names from the markup wiki-lib.ts builds

Invariants:
- Every rule is scoped to `#wiki`, so markdown element styles do not reach the rest of the page

Facts:
- The typography copies gigachad-bot's rendered markdown (`src/frontend/components/content/markdown/markdown.css`) by hand; nothing keeps the two in step

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)
