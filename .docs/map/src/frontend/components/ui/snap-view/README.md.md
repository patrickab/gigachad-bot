# `src/frontend/components/ui/snap-view/README.md`

Guide to views that float, dock or fill a tab: how to add one, make it a sidebar mode and open its entries.

It covers defining a view, sidebar tools (modes) with their navigator, stage and inspector, the pattern of an overview on the left with content on the right, views that must stay in their tab, file ownership and the frame's look.

Provides:
- The contract a feature follows to add a view

Invariants:
- A view's kind name is stored with open views and is never renamed
- The app imports every view definition at its start, or a reload cannot restore views of that kind

Facts:
- A view's content lies outside every tab, so `useTab()` throws there; it opens tabs with `useOpenItem()`

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)
