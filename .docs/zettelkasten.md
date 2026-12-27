# Zettelkasten

Your personal collection of notes, written by agents from your conversations. When a thread has worked out something worth keeping, one sentence turns it into a note you can read up on later. The notes are plain Markdown files that also open in Obsidian.

## Your first note

1. In a coding thread, write: "write a note about Raft leader election to my zk"
2. Keep working. The note is written in the background from everything the thread knows
3. Open it from the card that appears in the thread, or with the books icon at the top of the sidebar, which lists your notes. A note opens at the right beside the chat, where the pencil edits it. When an agent changes a note, a link to it stands below the change

"zk" is short for zettelkasten. Agents write notes only when told to.

## Asking for what you want

| You want | Say |
|---|---|
| A certain focus | "… focus on why the timeouts are random" |
| A certain folder | "… put it into Databases" |
| A change to a note | "add split votes to my zk note on Raft" |
| An answer from your notes | "what does my zk say about consensus?" |

Without a folder from you, a small model picks one and adds tags. What it cannot place lands under "Unsorted".

## Finding notes

Separate search terms with spaces: a note must match all of them. Upper and lower case do not matter.

| Search | Finds |
|---|---|
| `election timeout` | Notes with both words |
| `#raft` | Notes tagged `raft`, and longer tags such as `raft-log` |
| `/databases` | Notes in that folder, and in folders or with file names that start the same, such as `databases-old` |
| `#raft /databases` | Tag and folder |
| `#raft\|/databases` | Tag or folder |

- Each term is a JavaScript regular expression, so `elect(ion|ed)` works too
- An expression that takes too long, for example with a repetition inside a repetition, is refused with a message
- Notes that match in folder, name, tags or title come first. Those that only hold the characters in their text follow
- A click on a tag finds exactly that tag
- Agents search the same way

## Reading and organising

- **Unread**: new notes are marked until you open them, and so are notes an agent revised with its file tools. Changes made through bash are not marked
- **Links**: `[[raft-leader-election]]` links to the note with that file name, which then lists yours under "Linked from"
- **Graph**: shows how your notes connect. Larger dots are longer notes
- **Edit**: the pencil opens the whole note with its header. You can also move and delete notes, and create and rename folders, and delete empty ones
- **Visuals**: while editing, insert a plot, diagram or mind map you saved from a chat

## Your files

Notes are plain Markdown files in `~/zettelkasten`, with one level of folders. Set `ZK_ROOT` to keep them elsewhere.

| App | Works with your notes | How |
|---|---|---|
| **Obsidian** | Yes, on the same files | Open `~/zettelkasten` as a vault. Plain `[[file-name]]` links (same upper and lower case) and the header's `tags` work in both apps. Links to a heading or with a folder, and `#tags` in the text, work only in Obsidian |
| **Neovim, VS Code, …** | Yes, on the same files | Open the folder |
| **Notion** | As a one-time copy | Zip the folder, then Settings → Import. Later changes are not synced, `[[name]]` links and the header may arrive as plain text |

- Keep notes at most one folder deep: gigachad does not show deeper ones
- Give every note its own file name, across all folders: of two with the same name gigachad shows only one
- Notes changed in another app are not marked as unread

```markdown
---
title: Raft leader election
summary: How a cluster agrees on one leader
tags:
  - consensus
  - raft
created: 2027-01-14
---

A node that hears nothing from a leader for a while becomes a candidate...
```

The header is optional: without a title, a note shows its file name. Entries you add yourself are kept.

## Good to know

- Only coding threads started in gigachad can use the zettelkasten, not document chats, supervisors or Pi in the terminal
- If gigachad restarts while a note is being written, the note is probably lost and you are told. Ask for it again
- The phone shows a written note only as plain data with its name and title, and cannot open it yet
