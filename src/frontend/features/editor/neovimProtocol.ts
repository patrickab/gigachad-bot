/** The JSON frames between the browser and a backend Neovim session, as `src/backend/routes/neovim.py` documents them. */

/** What the app asks of a session. `open_file`, `renamed` and `set_content` wait while it is being opened, the others need it open. */
export type NeovimCommand =
  /** Show the buffer of `path`, loading it from disk when not open yet. A positive `line` puts the cursor there at 0-based UTF-8 byte `column`. The buffer shown before keeps its unsaved edits, nothing is saved. */
  | { type: "open_file"; path: string; line?: number; column?: number }
  /** The file of `path` holds `content` now. Its buffer takes the text, or merges it into its unsaved edits, which stay unsaved: where both changed a line, `content` wins. Ignored for a file that is not open. */
  | { type: "set_content"; content: string; path: string }
  /** An edit of `path` made from `base`, a text with unsaved edits: the buffer takes the change to `content` as unsaved too. */
  | { type: "edit_content"; content: string; base: string; path: string }
  /** Save the buffer of `path` like `:w` when it has unsaved edits. */
  | { type: "write"; path: string }
  /** Show the text between two places (0-based row, 0-based UTF-8 byte column, `last` exclusive) like a visual selection, the cursor stays. Without them it ends. */
  | { type: "show_passage"; path: string; first?: [number, number]; last?: [number, number] }
  /** The file of buffer `from` was renamed to `path`, the buffer keeps its text and unsaved edits. */
  | { type: "renamed"; from: string; path: string }
  /** Insert lines below the cursor of the shown buffer. */
  | { type: "insert_lines"; text: string }
  /** Insert a Beamer frame after the frame enclosing the cursor, else below the cursor. */
  | { type: "insert_frame"; text: string }
  /** `path` fills the cursor line's first `example-image` placeholder, else the lines of `reference` go below the cursor. */
  | { type: "insert_image"; path: string; reference: string }
  /** Neovim shows `text` as an error. */
  | { type: "message"; text: string }

export const WAITS_FOR_OPEN: ReadonlySet<NeovimCommand["type"]> = new Set(["open_file", "renamed", "set_content"])

/** Frames that keep the terminal itself running. */
export type NeovimSessionFrame =
  | { type: "open"; path: string; filename: string; content: string; base_content?: string; ask_keymap: boolean; notebook?: boolean; rows: number; cols: number }
  | { type: "resize"; rows: number; cols: number }
  | { type: "saved"; id: number; content: string }
  | { type: "saved"; id: number; error: string }
  | { type: "background"; light: boolean }
  | { type: "clipboard"; id: number; text: string }
  | { type: "clipboard"; id: number; error: string }

/** What a session reports to the app. */
export type NeovimEvent =
  /** Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at `path`. */
  | { type: "selection"; path: string; start_line: number; end_line: number; text: string }
  /** Neovim itself (`:bnext`) put the buffer of another open file on screen. Not sent after `open_file`. */
  | { type: "switched"; path: string }
  /** `open_file` could not load the file or reach its line. */
  | { type: "open_failed"; path: string; message: string }
  /** The notebook buffer `path` ran the cell holding its 1-based `line` (`<S-CR>`/`<C-CR>`), after the save before it resolved. */
  | { type: "run_cell"; path: string; line: number }
  /** Normal-mode `<leader>v` in a `.tex` buffer asked for the PDF spot of 1-based `line` of the file at `path`. */
  | { type: "forward_search"; path: string; line: number }

/** Every frame of a session. `save` and `clipboard_read` are answered under their `id`. */
export type NeovimReport =
  | NeovimEvent
  | { type: "save"; id: number; path: string; content: string; base: string }
  | { type: "clipboard_read"; id: number; path: string }
  | { type: "written"; path: string; error: string | null }
  | { type: "unsaved"; path: string; content: string | null }
  | { type: "yank"; content: string }
  | { type: "leave" }
  | { type: "exit"; code: number }

/** One handler per event type, each optional. */
export type NeovimEventHandlers = Partial<{ [K in NeovimEvent["type"]]: (event: Extract<NeovimEvent, { type: K }>) => void }>

/** The frame `command` goes out as: `open_file` names no column for column 0 and neither without a line. */
export function wireFrame(command: NeovimCommand): NeovimCommand {
  if (command.type !== "open_file") return command
  const { type, path, line, column } = command
  if (line === undefined) return { type, path }
  return column ? { type, path, line, column } : { type, path, line }
}

export function dispatchNeovimEvent(handlers: NeovimEventHandlers, event: NeovimEvent): void {
  const handle = handlers[event.type] as ((event: NeovimEvent) => void) | undefined
  handle?.(event)
}
