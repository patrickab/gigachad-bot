# `src/frontend/components/ui/snap-view/README.md`

Guide to floating views that snap into the sidebar, side panel or a tab, and how to add one.

It covers defining a view, the sidebar tools, the pattern of an overview on the left with content on the right, views that must stay in their tab, which file owns what and the frame's look.

Provides:
- The contract a feature follows to add a floating view

Invariants:
- A view's kind name is stored with open views and is never renamed
- The app imports every view definition at its start, or a reload cannot restore views of that kind

## Directory

- [`src/frontend/components/ui/snap-view/`](../snap-view.md)
