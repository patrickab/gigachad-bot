# `src/lib/host_programs/neovim_setup.lua`

Wires the embedded Neovim's saves, yanks, clipboard and keys to the app over an RPC channel.

The Python session runs this chunk inside Neovim once the user's config has loaded. It defines the global `gigachad_*` functions the session calls and the autocommands and keymaps that report back to it.

Consumes:
- Options from `...`: RPC channel, first document, baseline path, keymaps, and whether it owns the clipboard or edits a notebook
- A peer on the channel that answers the `save`, `base` and `paste` requests

Provides:
- Buffers whose `:w` sends the text to the peer instead of writing a file
- A refused save reads `Save failed: <reason>` without a stack trace; `gigachad_write` answers that text, another write failure whole, or nil
- Notifications for yank, selection, document switch, leaving via `<Esc>`, cell run, forward search and unsaved Markdown text
- Outside text applied as changed ranges only, so cursor, view and marks stay, with a short highlight
- Notebook buffers with `<S-CR>`/`<C-CR>` cell runs after a successful save, and a read-only diff baseline when given

Invariants:
- The `# %%` cell marker rule must agree with `CELL_MARKER` of the frontend's notebookText.ts (`tests/support/notebook_text_cases.json`)

Facts:
- It is one chunk executed with arguments, not a module to `require`
- A refused save is raised as a table error, because Neovim appends a stack trace to an error raised as a string
- `more` is turned off because Neovim answers no RPC request while waiting at a hit-enter or more prompt
- Virtual notebook buffers keep an empty `buftype`, else `vim.fs.root` ignores the name and the LSP finds no project
- A renamed notebook buffer is written once as a no-op, else a file existing at the new name makes `:w` fail with E13
- It replaces `vim.diagnostic.set` to drop diagnostics on IPython magic and shell lines of notebooks
- The user's own normal-mode `<Esc>` mapping still runs before focus is handed back
- Only paste commands of normal and visual mode ask the browser's clipboard; other reads get the last copy, so plugins trigger no paste prompt

## Directory

- [`src/lib/host_programs/`](../host_programs.md)
