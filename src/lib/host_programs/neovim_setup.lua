
-- Runs inside the embedded Neovim and ties its saves, yanks, clipboard and keys to the app, over the RPC channel of
-- `lib.host_programs.neovim_rpc`, which loads this file. `lib.host_programs.neovim_session` runs it with its `options`.
-- It is one chunk that reads its argument from `...`, not a module to `require`.
local options = ...
local channel, own_clipboard = options.channel, options.own_clipboard
local base_path = options.base_path
if base_path == vim.NIL then base_path = nil end
-- A message longer than the command line would stop Neovim at a hit-enter or "more" prompt, and a stopped Neovim answers no request
-- (an LSP client quitting is such a message). Set after the user's config, the messages wait and go away by themselves
vim.o.more = false
pcall(function() vim.o.messagesopt = "wait:2000,history:500" end)

-- Buffers of the documents by id, and back
local tracked = {}
local ids = {}
local current_id = nil

local function buffer_of(id)
  local buffer = tracked[id]
  if buffer == nil or not vim.api.nvim_buf_is_loaded(buffer) then error("No open buffer for " .. id, 0) end
  return buffer
end

-- Virtual names of the notebook texts' buffers, the name each one keeps, and the autocmd refusing `:r` of it. `:r` fires no
-- autocmd of the buffer it reads into, so reads are refused by name, from any buffer.
local virtual_names = {}
local read_refusals = {}

local function set_virtual_name(buffer, name)
  virtual_names[buffer] = name
  if read_refusals[buffer] ~= nil then vim.api.nvim_del_autocmd(read_refusals[buffer]) end
  read_refusals[buffer] = nil
  if name == nil then return end
  read_refusals[buffer] = vim.api.nvim_create_autocmd("FileReadCmd", {
    pattern = vim.fn.escape(name, [[\*?[]{},]]),
    callback = function() vim.api.nvim_echo({ { "The notebook text has no file to read" } }, true, {}) end,
  })
end

local function untrack(id)
  local buffer = tracked[id]
  tracked[id] = nil
  if buffer ~= nil then
    ids[buffer] = nil
    set_virtual_name(buffer, nil)
  end
  if current_id == id then current_id = nil end
end

local function buffer_text(buffer)
  local lines = vim.api.nvim_buf_get_lines(buffer, 0, -1, false)
  if #lines == 1 and lines[1] == "" then return "" end
  local text = table.concat(lines, "\n")
  if vim.bo[buffer].eol or vim.bo[buffer].fixeol then text = text .. "\n" end
  return text
end

local function stored_lines(buffer, text)
  local lines = vim.split(text, "\n", { plain = true })
  if #lines > 1 and lines[#lines] == "" then table.remove(lines) else vim.bo[buffer].eol = false end
  return lines
end

local diff_lines = (vim.text and vim.text.diff) or vim.diff
local remote_edit_namespace = vim.api.nvim_create_namespace("gigachad_remote_edit")
local remote_edit_generations = {}
local REMOTE_EDIT_HIGHLIGHT_MS = 1500

local function highlight_remote_edit(buffer, first, count)
  local generation = (remote_edit_generations[buffer] or 0) + 1
  remote_edit_generations[buffer] = generation
  for line = first, first + count - 1 do
    vim.api.nvim_buf_set_extmark(buffer, remote_edit_namespace, line, 0, { line_hl_group = "DiffText" })
  end
  vim.defer_fn(function()
    if generation == remote_edit_generations[buffer] and vim.api.nvim_buf_is_valid(buffer) then
      vim.api.nvim_buf_clear_namespace(buffer, remote_edit_namespace, 0, -1)
    end
  end, REMOTE_EDIT_HIGHLIGHT_MS)
end

-- Rewrites only the changed line ranges, bottom-up, so cursor, view and marks stay on their text.
local function apply_text(buffer, text)
  local new_lines = stored_lines(buffer, text)
  local old_lines = vim.api.nvim_buf_get_lines(buffer, 0, -1, false)
  local hunks = diff_lines(table.concat(old_lines, "\n") .. "\n", table.concat(new_lines, "\n") .. "\n", { result_type = "indices" })
  vim.api.nvim_buf_clear_namespace(buffer, remote_edit_namespace, 0, -1)
  for index = #hunks, 1, -1 do
    local start_old, count_old, start_new, count_new = unpack(hunks[index])
    local first = count_old > 0 and start_old - 1 or start_old
    local replacement = vim.list_slice(new_lines, start_new, start_new + count_new - 1)
    vim.api.nvim_buf_set_lines(buffer, first, first + count_old, false, replacement)
    highlight_remote_edit(buffer, first, count_new)
  end
end

-- Reports the unsaved text of Markdown documents to the caller, which renders it: at most every `REPORT_MS` while it changes, and
-- once without a text when the buffer agrees with the stored file again.
local REPORT_MS = 100
local watched, report_waits, reported = {}, {}, {}

local function is_markdown(id) return id:lower():match("%.md$") ~= nil end

local function report_unsaved(buffer)
  local id = ids[buffer]
  if id == nil or not is_markdown(id) or not vim.api.nvim_buf_is_loaded(buffer) then return end
  local modified = vim.bo[buffer].modified
  if not modified and not reported[buffer] then return end
  reported[buffer] = modified
  vim.rpcnotify(channel, "unsaved", id, modified and buffer_text(buffer) or vim.NIL)
end

local function report_soon(buffer)
  if not watched[buffer] or report_waits[buffer] then return end
  report_waits[buffer] = true
  vim.defer_fn(function()
    report_waits[buffer] = nil
    report_unsaved(buffer)
  end, REPORT_MS)
end

-- Follows the changes of the loaded `buffer` when it holds a Markdown document. `:e!` detaches it, so it is attached again.
local function watch_text(buffer)
  if ids[buffer] == nil or watched[buffer] or not is_markdown(ids[buffer]) or not vim.api.nvim_buf_is_loaded(buffer) then return end
  watched[buffer] = vim.api.nvim_buf_attach(buffer, false, {
    on_lines = function() report_soon(buffer) end,
    on_reload = function() report_soon(buffer) end,
    on_detach = function()
      watched[buffer] = nil
      vim.schedule(function()
        watch_text(buffer)
        report_soon(buffer)
      end)
    end,
  })
end

-- The text `:w` would store, whether it has unsaved edits, and the change tick `gigachad_set_text` checks.
function _G.gigachad_buffer_state(id)
  local buffer = buffer_of(id)
  return { text = buffer_text(buffer), modified = vim.bo[buffer].modified, tick = vim.api.nvim_buf_get_changedtick(buffer) }
end

-- Shows `text` as one undo step, false without a change when the buffer moved past `tick`.
-- `dirty` says whether the text has unsaved edits; without it the buffer keeps its state (unmodified: the text is on disk).
function _G.gigachad_set_text(id, text, tick, dirty)
  local buffer = buffer_of(id)
  if tick ~= vim.api.nvim_buf_get_changedtick(buffer) then return false end
  local modified = vim.bo[buffer].modified
  if type(dirty) == "boolean" then modified = dirty end
  if text ~= buffer_text(buffer) then apply_text(buffer, text) end
  vim.bo[buffer].modified = modified
  report_soon(buffer)
  return true
end

-- Wipes the buffers other than `keep` named `name`.
local function wipe_named(name, keep)
  for _, other in ipairs(vim.api.nvim_list_bufs()) do
    if other ~= keep and vim.api.nvim_buf_get_name(other) == name then vim.api.nvim_buf_delete(other, { force = true }) end
  end
end

-- Names `buffer` `new_path`, keeping its modified flag. A buffer left under that name by an earlier rename would refuse it (E95),
-- the unloaded one Neovim leaves under the old name goes too, so `:e #` reads no file there.
local function rename_buffer(buffer, new_path)
  local modified = vim.bo[buffer].modified
  local old_path = vim.api.nvim_buf_get_name(buffer)
  if old_path == new_path then return end
  wipe_named(new_path, buffer)
  vim.api.nvim_buf_set_name(buffer, new_path)
  wipe_named(old_path, buffer)
  vim.bo[buffer].modified = modified
end

-- Sends the event of a keymap pressed in `buffer`: from visual mode with the id and the selected lines (leaving visual mode),
-- else with the id and the cursor line.
local function notify_keymap(buffer, keymap)
  local id = ids[buffer]
  if id == nil then return end
  if keymap.mode ~= "x" then
    vim.rpcnotify(channel, keymap.event, id, vim.api.nvim_win_get_cursor(0)[1])
    return
  end
  local first, last = vim.fn.line("v"), vim.fn.line(".")
  if first > last then first, last = last, first end
  vim.cmd("normal! \27")
  local lines = vim.api.nvim_buf_get_lines(buffer, first - 1, last, false)
  vim.rpcnotify(channel, keymap.event, { path = id, start_line = first, end_line = last, text = table.concat(lines, "\n") })
end

local mapped = {} -- per buffer, the indexes of the keymaps installed in it

-- Installs the keymaps whose `suffix` (if any) ends `buffer`'s id and removes the ones a rename made stop applying.
local function install_keymaps(buffer)
  mapped[buffer] = mapped[buffer] or {}
  for index, keymap in ipairs(options.keymaps) do
    local id = ids[buffer]
    local applies = keymap.suffix == nil or (id ~= nil and vim.endswith(id, keymap.suffix))
    if applies then
      vim.keymap.set(keymap.mode, keymap.lhs, function() notify_keymap(buffer, keymap) end, { buffer = buffer })
    elseif mapped[buffer][index] then
      vim.keymap.del(keymap.mode, keymap.lhs, { buffer = buffer })
    end
    mapped[buffer][index] = applies
  end
end

-- Renames the buffer for a file that was renamed, `:w` and the saved message follow the new name.
function _G.gigachad_rename(id, new_id, new_path)
  local buffer = buffer_of(id)
  -- Reported under the new id again, when that is a Markdown document too
  if reported[buffer] then vim.rpcnotify(channel, "unsaved", id, vim.NIL) end
  reported[buffer] = nil
  if virtual_names[buffer] ~= nil then set_virtual_name(buffer, new_path) end
  rename_buffer(buffer, new_path)
  tracked[id] = nil
  tracked[new_id] = buffer
  ids[buffer] = new_id
  if current_id == id then current_id = new_id end
  install_keymaps(buffer)
  watch_text(buffer)
  report_soon(buffer)
end

-- The window the documents show in: the current one, else the first window showing a document.
local function work_window()
  local current = vim.api.nvim_get_current_win()
  if ids[vim.api.nvim_win_get_buf(current)] ~= nil then return current end
  for _, window in ipairs(vim.api.nvim_tabpage_list_wins(0)) do
    if ids[vim.api.nvim_win_get_buf(window)] ~= nil then return window end
  end
  return current
end

-- Makes the work window show the document, which stays loaded behind other documents.
local function display(id)
  local buffer = tracked[id]
  local window = work_window()
  current_id = id
  vim.api.nvim_set_current_win(window)
  vim.api.nvim_win_set_buf(window, buffer)
  vim.bo[buffer].bufhidden = "hide"
  watch_text(buffer)
end

-- Inserts the lines of `text` below the cursor of the shown document, the cursor lands on the first one.
function _G.gigachad_insert_lines(text)
  local window = work_window()
  local lines = vim.split(text, "\n", { plain = true })
  if #lines > 1 and lines[#lines] == "" then table.remove(lines) end
  local row = vim.api.nvim_win_get_cursor(window)[1]
  vim.api.nvim_buf_set_lines(vim.api.nvim_win_get_buf(window), row, row, false, lines)
  vim.api.nvim_win_set_cursor(window, { row + 1, 0 })
end

-- The lines of the shown document, its 1-based cursor row, its buffer and its change tick, which `gigachad_insert_at` and
-- `gigachad_set_line` check.
function _G.gigachad_cursor_state()
  local window = work_window()
  local buffer = vim.api.nvim_win_get_buf(window)
  return {
    lines = vim.api.nvim_buf_get_lines(buffer, 0, -1, false),
    row = vim.api.nvim_win_get_cursor(window)[1],
    buffer = buffer,
    tick = vim.api.nvim_buf_get_changedtick(buffer),
  }
end

-- Whether the work window still shows `buffer` at change tick `tick`; the handle is compared first, so a wiped buffer's
-- tick is never read.
local function unchanged(window, buffer, tick)
  return vim.api.nvim_win_get_buf(window) == buffer and vim.api.nvim_buf_get_changedtick(buffer) == tick
end

-- Inserts `lines` below line `row` (0: above the first) of the shown document and puts the cursor on line `cursor_row`,
-- false without a change when the work window no longer shows `buffer` or it moved past `tick`.
function _G.gigachad_insert_at(row, lines, cursor_row, buffer, tick)
  local window = work_window()
  if not unchanged(window, buffer, tick) then return false end
  vim.api.nvim_buf_set_lines(buffer, row, row, false, lines)
  vim.api.nvim_win_set_cursor(window, { cursor_row, 0 })
  return true
end

-- Replaces line `row` of the shown document with `text`, false without a change when the work window no longer shows
-- `buffer` or it moved past `tick`.
function _G.gigachad_set_line(row, text, buffer, tick)
  if not unchanged(work_window(), buffer, tick) then return false end
  vim.api.nvim_buf_set_lines(buffer, row - 1, row, false, { text })
  return true
end

-- Shows `text` as an error message.
function _G.gigachad_show_error(text)
  vim.api.nvim_echo({ { text, "ErrorMsg" } }, true, {})
end

-- The view while a passage out of sight is shown, see `gigachad_show_passage`
local peek = nil
local peek_keys = vim.api.nvim_create_namespace("gigachad_passage_keys")

-- Moves the cursor of the shown document to `line` (clamped to the buffer) and 0-based byte `column` (clamped to the line,
-- 0 without one), centred like `zz`.
function _G.gigachad_goto_line(line, column)
  -- A real jump: the view from before a peek must not come back
  peek = nil
  vim.on_key(nil, peek_keys)
  local window = work_window()
  local buffer = vim.api.nvim_win_get_buf(window)
  local row = math.max(1, math.min(line, vim.api.nvim_buf_line_count(buffer)))
  local text = vim.api.nvim_buf_get_lines(buffer, row - 1, row, false)[1] or ""
  vim.api.nvim_win_set_cursor(window, { row, math.max(0, math.min(column or 0, #text - 1)) })
  vim.api.nvim_win_call(window, function() vim.cmd("normal! zz") end)
end

-- Shows a passage of the document like a visual selection, without selecting: the cursor stays where the user has it.
-- The view moves only in normal mode and only when the passage is out of sight. A window cannot show lines without its
-- cursor, so the cursor goes along until the passage is cleared or a key is pressed: both put it back first.
-- `first` and `last` are { 0-based row, 0-based byte column }, `last` exclusive; nil clears. False when the text is not there.
local passage_namespace = vim.api.nvim_create_namespace("gigachad_passage")

local function end_peek()
  local shown = peek
  peek = nil
  vim.on_key(nil, peek_keys)
  if shown == nil or not vim.api.nvim_win_is_valid(shown.window) then return end
  if vim.api.nvim_win_get_buf(shown.window) ~= shown.buffer then return end
  vim.api.nvim_win_call(shown.window, function()
    local now = vim.fn.winsaveview()
    if now.lnum == shown.moved.lnum and now.col == shown.moved.col and now.topline == shown.moved.topline then
      vim.fn.winrestview(shown.before)
    end
  end)
end

local function peek_at(window, buffer, row)
  if vim.api.nvim_get_mode().mode ~= "n" then return end
  vim.api.nvim_win_call(window, function()
    if row + 1 >= vim.fn.line("w0") and row + 1 <= vim.fn.line("w$") then return end
    local before = vim.fn.winsaveview()
    vim.api.nvim_win_set_cursor(window, { row + 1, 0 })
    vim.cmd("normal! zz")
    peek = { window = window, buffer = buffer, before = before, moved = vim.fn.winsaveview() }
    vim.on_key(end_peek, peek_keys)
  end)
end

function _G.gigachad_show_passage(id, first, last)
  for buffer in pairs(ids) do
    if vim.api.nvim_buf_is_valid(buffer) then vim.api.nvim_buf_clear_namespace(buffer, passage_namespace, 0, -1) end
  end
  end_peek()
  local buffer = tracked[id]
  if type(first) ~= "table" or buffer == nil or not vim.api.nvim_buf_is_loaded(buffer) then return false end
  local is_marked = pcall(vim.api.nvim_buf_set_extmark, buffer, passage_namespace, first[1], first[2], {
    end_row = last[1], end_col = last[2], hl_group = "Visual", priority = 250,
  })
  local window = work_window()
  if is_marked and vim.api.nvim_win_get_buf(window) == buffer then peek_at(window, buffer, first[1]) end
  return is_marked
end

-- Set by a `:w` the caller stored, so `<C-CR>` runs a cell only after a save that went through
local saved = false

-- `# %%`, alone or followed by whitespace and a title or kind
local function is_marker(line) return line == "# %%" or line:match("^# %%%%%s") ~= nil end

-- 0-based rows of a notebook text that are IPython, not Python: line magics (`%time f()`), shell escapes (`!pip`), assigned ones
-- (`files = !ls`) and every line of a cell from a cell magic (`%%bash`) on
local function ipython_rows(buffer)
  local rows, in_cell_magic = {}, false
  for row, line in ipairs(vim.api.nvim_buf_get_lines(buffer, 0, -1, false)) do
    if is_marker(line) then
      in_cell_magic = false
    else
      in_cell_magic = in_cell_magic or line:match("^%%%%") ~= nil
      if in_cell_magic or line:match("^%s*[%%!]") or line:match("^%s*[%w_.,%s]+=%s*[%%!]") then rows[row - 1] = true end
    end
  end
  return rows
end

-- Diagnostics starting on a notebook text's IPython rows are dropped: there an LSP or linter only reports Python syntax errors
local set_diagnostics = vim.diagnostic.set
vim.diagnostic.set = function(namespace, bufnr, diagnostics, opts)
  local buffer = (bufnr == nil or bufnr == 0) and vim.api.nvim_get_current_buf() or bufnr
  if virtual_names[buffer] ~= nil and vim.api.nvim_buf_is_loaded(buffer) then
    local rows = ipython_rows(buffer)
    diagnostics = vim.tbl_filter(function(diagnostic) return not rows[diagnostic.lnum] end, diagnostics)
  end
  return set_diagnostics(namespace, bufnr, diagnostics, opts)
end

-- Saves the notebook text (`:w`), then tells the caller to run the cell at the cursor. With `advance` the cursor moves on to the
-- first line of the next cell, a new cell is appended after the last one.
local function run_cell(buffer, advance)
  saved = false
  local ok, failure = pcall(vim.cmd.write)
  if not saved then
    if not ok then vim.api.nvim_echo({ { tostring(failure), "ErrorMsg" } }, true, {}) end
    return
  end
  local window = vim.api.nvim_get_current_win()
  local row = vim.api.nvim_win_get_cursor(window)[1]
  vim.rpcnotify(channel, "run_cell", ids[buffer], row)
  if not advance then return end
  for offset, line in ipairs(vim.api.nvim_buf_get_lines(buffer, row, -1, false)) do
    if is_marker(line) then
      local target = row + offset + 1
      if target > vim.api.nvim_buf_line_count(buffer) then vim.api.nvim_buf_set_lines(buffer, -1, -1, false, { "" }) end
      vim.api.nvim_win_set_cursor(window, { target, 0 })
      return
    end
  end
  vim.api.nvim_buf_set_lines(buffer, -1, -1, false, { "", "# %%", "" })
  vim.api.nvim_win_set_cursor(window, { vim.api.nvim_buf_line_count(buffer), 0 })
end

-- A notebook's text under the virtual name `name`: never read from (`:r` of it is refused) or written to it, no swap or undo
-- file. A rename the caller did not ask for (`:sav`, `:file`) is undone once the command finished. The empty `buftype` stays,
-- else `vim.fs.root` would ignore the name and the LSP would find no project.
local function virtualize(buffer, name)
  set_virtual_name(buffer, name)
  vim.bo[buffer].swapfile = false
  vim.bo[buffer].undofile = false
  local loaded = false
  vim.api.nvim_create_autocmd("BufReadCmd", {
    buffer = buffer,
    callback = function()
      local ok, text = pcall(vim.rpcrequest, channel, "base", ids[buffer])
      if not ok then error("Reload failed: " .. tostring(text), 0) end
      local levels = vim.bo[buffer].undolevels -- the global one stays in charge unless the buffer had its own
      if not loaded then vim.bo[buffer].undolevels = -1 end -- the first text is no undo step
      vim.api.nvim_buf_set_lines(buffer, 0, -1, false, stored_lines(buffer, text))
      vim.bo[buffer].undolevels = levels
      vim.bo[buffer].modified = false
      loaded = true
      vim.api.nvim_buf_call(buffer, function() pcall(vim.cmd, "filetype detect") end)
    end,
  })
  vim.api.nvim_create_autocmd({ "FileWriteCmd", "FileAppendCmd" }, {
    buffer = buffer,
    callback = function() vim.api.nvim_echo({ { "The notebook is only written whole, with :w" } }, true, {}) end,
  })
  vim.api.nvim_create_autocmd("BufFilePost", {
    buffer = buffer,
    callback = function()
      vim.schedule(function()
        if virtual_names[buffer] ~= nil and vim.api.nvim_buf_is_valid(buffer) then rename_buffer(buffer, virtual_names[buffer]) end
      end)
    end,
  })
  for key, advance in pairs({ ["<S-CR>"] = true, ["<C-CR>"] = false }) do
    vim.keymap.set({ "n", "i" }, key, function() run_cell(buffer, advance) end, { buffer = buffer })
  end
end

-- `save` answers { text = stored text, merged = whether edits made elsewhere changed the buffer's text }. A `virtual` buffer is a
-- notebook's text named `name`, the others are private copies.
local function track(name, id, virtual)
  if tracked[id] ~= nil then untrack(id) end
  local buffer = vim.fn.bufadd(name)
  vim.bo[buffer].buflisted = true -- `bufadd` leaves it unlisted, `:bnext` would skip it
  tracked[id] = buffer
  ids[buffer] = id
  vim.api.nvim_create_autocmd("BufWriteCmd", {
    buffer = buffer,
    callback = function()
      local text = buffer_text(buffer)
      local ok, stored = pcall(vim.rpcrequest, channel, "save", ids[buffer], text)
      if not ok then error("Save failed: " .. tostring(stored), 0) end
      if stored.text ~= buffer_text(buffer) then apply_text(buffer, stored.text) end
      vim.bo[buffer].modified = false
      report_soon(buffer)
      saved = true
      local name = vim.fn.fnamemodify(vim.api.nvim_buf_get_name(buffer), ":t")
      local message = stored.merged and "Saved, merged with the agent's edits" or "Saved " .. name
      vim.api.nvim_echo({ { message } }, false, {})
    end,
  })
  install_keymaps(buffer)
  if virtual then virtualize(buffer, name) end
end

-- Saves the document like `:w` when it has unsaved edits. Answers why it could not, nil once it is stored.
function _G.gigachad_write(id)
  local buffer = buffer_of(id)
  if not vim.bo[buffer].modified then return nil end
  local ok, failure = pcall(vim.api.nvim_buf_call, buffer, function() vim.cmd("silent write") end)
  if not ok then return tostring(failure) end
  return nil
end

-- Opens a private copy as a new document and shows it.
function _G.gigachad_open(private_path, id)
  track(private_path, id)
  display(id)
end

-- Shows an open document, false when its buffer is gone (unloaded or deleted) and the document has to be opened again.
function _G.gigachad_show(id)
  local buffer = tracked[id]
  if buffer == nil then return false end
  if not vim.api.nvim_buf_is_loaded(buffer) then
    untrack(id)
    vim.api.nvim_buf_delete(buffer, { force = true })
    return false
  end
  display(id)
  return true
end

if options.notebook == true then
  local empty = vim.api.nvim_get_current_buf() -- the empty placeholder file Neovim started on
  track(options.first_path, options.first_id, true)
  display(options.first_id)
  if vim.api.nvim_buf_is_valid(empty) and empty ~= tracked[options.first_id] then vim.api.nvim_buf_delete(empty, { force = true }) end
else
  track(options.first_path, options.first_id)
  display(options.first_id)
end

vim.api.nvim_create_autocmd("BufEnter", {
  callback = function(event)
    local id = ids[event.buf]
    if id == nil or id == current_id then return end
    current_id = id
    vim.rpcnotify(channel, "switched", id)
  end,
})

vim.api.nvim_create_autocmd("BufDelete", {
  callback = function(event)
    local id = ids[event.buf]
    if id == nil then return end
    if reported[event.buf] then vim.rpcnotify(channel, "unsaved", id, vim.NIL) end
    reported[event.buf] = nil
    untrack(id)
  end,
})

vim.api.nvim_create_autocmd("TextYankPost", {
  callback = function()
    -- Deletes (`x`, `d`, `c`) reach the clipboard like Neovim's `unnamedplus` does: only through the unnamed, `+` or `*` register
    local event = vim.v.event
    if event.operator ~= "y" and event.regname ~= "" and event.regname ~= "+" and event.regname ~= "*" then return end
    local text = table.concat(vim.v.event.regcontents, "\n")
    if vim.v.event.regtype == "V" then text = text .. "\n" end
    vim.rpcnotify(channel, "yank", text)
  end,
})

-- `<Esc>` in normal mode hands focus back to the app. The user's mapping of it (read after their config ran) still runs first
local user_escape = vim.fn.maparg("<Esc>", "n", false, true)
local function run_user_escape()
  if vim.tbl_isempty(user_escape) then return end
  local keys = user_escape.rhs or ""
  if user_escape.callback ~= nil then
    local result = user_escape.callback()
    if user_escape.expr ~= 1 then return end
    keys = result or ""
  elseif user_escape.expr == 1 then
    keys = vim.api.nvim_eval(keys)
  end
  vim.api.nvim_feedkeys(vim.api.nvim_replace_termcodes(keys, true, true, true), user_escape.noremap == 1 and "n" or "m", false)
end
vim.keymap.set("n", "<Esc>", function()
  run_user_escape()
  vim.rpcnotify(channel, "leave")
end, { desc = "Give focus back to the app" })

if own_clipboard == true then
  -- What the last copy put in `+` or `*`, pasted when the browser cannot answer so `yy` then `p` works without its clipboard
  local yanked = { { "" }, "v" }

  local function copy(lines, regtype) yanked = { lines, regtype } end

  -- `{ lines, regtype }` for `text`: linewise when it ends with a newline. An empty register would be an error (E353) that
  -- replaces the message shown for a failed paste, one empty line pastes nothing
  local function register_of(text)
    local lines = vim.split(text, "\n", { plain = true })
    if #lines > 1 and lines[#lines] == "" then
      table.remove(lines)
      return { lines, "V" }
    end
    return { lines, "v" }
  end

  -- Only `p`-like commands of normal and visual mode ask the browser. Plugins read `+` in insert mode too (blink.cmp's
  -- snippet variables), each read would show the browser's paste prompt, they get the last copy
  local function is_paste_command()
    return vim.api.nvim_get_mode().mode:match("^[nvV\22]") ~= nil
  end

  local function paste()
    if not is_paste_command() then return yanked end
    local buffer = vim.api.nvim_get_current_buf()
    local ok, answer = pcall(vim.rpcrequest, channel, "paste", ids[buffer] or vim.api.nvim_buf_get_name(buffer))
    if not ok then answer = { error = tostring(answer) } end
    if answer.error ~= nil then
      _G.gigachad_show_error(answer.error)
      return yanked
    end
    return register_of(answer.text or "")
  end

  vim.g.clipboard = {
    name = "gigachad",
    copy = { ["+"] = copy, ["*"] = copy },
    paste = { ["+"] = paste, ["*"] = paste },
    cache_enabled = 0,
  }
  -- Neovim resolves the provider once, its script has to load again to take the new `vim.g.clipboard`
  vim.g.loaded_clipboard_provider = nil
  vim.cmd("runtime autoload/provider/clipboard.vim")
end

if base_path then
  local document_window = vim.api.nvim_get_current_win()
  vim.cmd("leftabove vertical split " .. vim.fn.fnameescape(base_path))
  local base_buffer = vim.api.nvim_get_current_buf()
  vim.bo[base_buffer].readonly = true
  vim.bo[base_buffer].modifiable = false
  vim.api.nvim_create_autocmd("BufWriteCmd", {
    buffer = base_buffer,
    callback = function() error("Baseline is read-only", 0) end,
  })
  vim.cmd("diffthis")
  vim.api.nvim_set_current_win(document_window)
  vim.cmd("diffthis")
end
