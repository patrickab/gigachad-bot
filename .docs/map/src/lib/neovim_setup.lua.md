# `src/lib/neovim_setup.lua`

Script run inside the embedded Neovim that ties its saves, yanks, clipboard and keys to the app

Neovim on its own would write files to disk and use the machine's clipboard. This script, sent by the backend once per editor session after the user's config has loaded, redirects the clipboard and the saves of the documents the app opened to the backend and installs the functions the backend calls to open, change and rename documents.

Consumes:
- One options table: RPC channel, name and id of the first document, optional baseline file, keymaps, and whether to take over the clipboard or treat the document as a notebook
- Backend answers to the requests `save` (`{text, merged}`), `base` (text) and `paste` (`{text}` or `{error}`)

Provides:
- The global `_G.gigachad_*` functions, called by name from the Python session: renaming one breaks the session without an import error
- Notifications `yank`, `leave`, `switched`, `run_cell` and the keymap events to the backend
- A read-only diff split beside the document when a baseline is given

Invariants:
- `more` stays off and messages time out: a Neovim waiting at a hit-enter prompt answers no request
- `+` asks the browser only for reads in normal and visual mode, a plugin's included; plugins read it in insert mode too, and each read would show the browser's paste prompt
- Edits from outside rewrite only changed line ranges, bottom-up, so cursor, view and marks stay on their text

State:
- Tables inside Neovim mapping document ids to buffers and back, the shown document, and the last copied text

Facts:
- A notebook buffer keeps an empty `buftype` although it has no file: otherwise `vim.fs.root` ignores its name and the language server finds no project
- Changing `vim.g.clipboard` takes effect only after the provider script is loaded again, because Neovim resolves the provider once
- `vim.diagnostic.set` is wrapped for the whole session to drop diagnostics on a notebook's IPython lines (magics, shell escapes)
- `<S-CR>` and `<C-CR>` run a cell only when the save before it went through
- Renaming wipes other buffers holding the old or new name, else Neovim refuses the name (E95) or `:e #` would read a file there
- Deletes reach the clipboard only through the unnamed, `+` or `*` register
- The user's own normal-mode `<Esc>` mapping still runs: its callback before `leave` is sent, but its keys are only queued by then and run after it

## Directory

- [`src/lib/`](../lib.md)
