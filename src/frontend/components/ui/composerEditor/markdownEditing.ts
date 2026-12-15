// Markdown editing keys and typing aids for the composer's CodeMirror editor.
// - Shift+Enter (plain Enter sends, see ComposerEditor.tsx) continues a `- ` / `* ` / `<n>. ` list item (numbers count up) and ends the list on an empty item
// - Typing ` ( [ { inserts the closing counterpart, a closing character steps over the same character,
//   the third backtick at the start of a line yields a fenced block, a selection is wrapped by ` $ ( [ { * _
// - Traps: every edit is one transaction (one undo step); `$` is never auto-closed; nothing pairs or
//   continues a list inside a code block
// - Needs the markdown language (syntax tree) and `history()` in the editor; ComposerEditor.tsx wires it in,
//   its own keys at `Prec.highest` run before this keymap at `Prec.high`
import { EditorSelection, Prec, type EditorState, type Extension } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { syntaxTree } from "@codemirror/language"
import { insertNewlineAndIndent } from "@codemirror/commands"
import type { SyntaxNode } from "@lezer/common"

const CLOSING_BY_OPENING: Record<string, string> = { "(": ")", "[": "]", "{": "}", "`": "`" }
const STEP_OVER_CHARACTERS = new Set([")", "]", "}", "`"])
const WRAP_CLOSING_BY_OPENING: Record<string, string> = {
  "`": "`", "$": "$", "(": ")", "[": "]", "{": "}", "*": "*", "_": "_",
}
const CODE_BLOCK_NODES = new Set(["FencedCode", "CodeBlock"])
const LIST_ITEM_PATTERN = /^(\s*)([-*]|\d+\.)( +)(.*)$/
const FENCE_START_PATTERN = /^(\s*)``$/
const PAIRS_BEFORE_PATTERN = /^$|^[\s)\]}`]/
const WORD_CHARACTER_PATTERN = /\w/

/** Editing keys and typing aids for markdown in the composer. */
export function markdownEditing(): Extension {
  return [
    Prec.high(keymap.of([{ key: "Shift-Enter", run: continueListOrBreakLine }])),
    EditorView.inputHandler.of(handleTypedCharacter),
  ]
}

function isInCodeBlock(state: EditorState, position: number): boolean {
  for (let node: SyntaxNode | null = syntaxTree(state).resolveInner(position, -1); node; node = node.parent) {
    if (CODE_BLOCK_NODES.has(node.name)) return true
  }
  return false
}

function continueListOrBreakLine(view: EditorView): boolean {
  return continueList(view) || insertNewlineAndIndent(view)
}

function continueList(view: EditorView): boolean {
  const { state } = view
  const cursor = state.selection.main
  const isSingleCursor = state.selection.ranges.length === 1 && cursor.empty
  if (!isSingleCursor || isInCodeBlock(state, cursor.head)) return false
  const line = state.doc.lineAt(cursor.head)
  if (cursor.head !== line.to) return false
  const item = LIST_ITEM_PATTERN.exec(line.text)
  if (!item) return false
  const [, indentation, marker, spacing, content] = item

  if (content.trim() === "") {
    view.dispatch({ changes: { from: line.from, to: line.to }, userEvent: "delete" })
    return true
  }
  const isNumbered = marker.endsWith(".")
  const nextMarker = isNumbered ? `${Number.parseInt(marker, 10) + 1}.` : marker
  const nextItemStart = `\n${indentation}${nextMarker}${spacing}`
  view.dispatch({
    changes: { from: cursor.head, insert: nextItemStart },
    selection: { anchor: cursor.head + nextItemStart.length },
    scrollIntoView: true,
    userEvent: "input",
  })
  return true
}

function handleTypedCharacter(view: EditorView, from: number, to: number, text: string): boolean {
  const { state } = view
  const main = state.selection.main
  const isPlainTyping = !view.composing && !state.readOnly && text.length === 1
  if (!isPlainTyping || from !== main.from || to !== main.to) return false
  if (isInCodeBlock(state, main.head)) return false
  if (!main.empty) return wrapSelections(view, text)
  return stepOver(view, text) || openFence(view, text) || insertPair(view, text)
}

function wrapSelections(view: EditorView, opening: string): boolean {
  const closing = WRAP_CLOSING_BY_OPENING[opening]
  if (!closing) return false
  const transaction = view.state.changeByRange(range => {
    if (range.empty) {
      return { changes: { from: range.from, insert: opening }, range: EditorSelection.cursor(range.from + 1) }
    }
    return {
      changes: [{ from: range.from, insert: opening }, { from: range.to, insert: closing }],
      range: EditorSelection.range(range.anchor + 1, range.head + 1),
    }
  })
  view.dispatch(transaction, { scrollIntoView: true, userEvent: "input.type" })
  return true
}

function stepOver(view: EditorView, character: string): boolean {
  const cursor = view.state.selection.main.head
  const nextCharacter = view.state.sliceDoc(cursor, cursor + 1)
  if (!STEP_OVER_CHARACTERS.has(character) || nextCharacter !== character) return false
  view.dispatch({ selection: { anchor: cursor + 1 }, scrollIntoView: true, userEvent: "select" })
  return true
}

/** Turn `` typed at the start of an otherwise empty line into a fenced block, cursor after the opening fence. */
function openFence(view: EditorView, character: string): boolean {
  if (character !== "`") return false
  const cursor = view.state.selection.main.head
  const line = view.state.doc.lineAt(cursor)
  const textBeforeCursor = line.text.slice(0, cursor - line.from)
  const fenceStart = FENCE_START_PATTERN.exec(textBeforeCursor)
  if (!fenceStart || cursor !== line.to) return false
  const indentation = fenceStart[1]
  view.dispatch({
    changes: { from: cursor, insert: `\`\n${indentation}\`\`\`` },
    selection: { anchor: cursor + 1 },
    scrollIntoView: true,
    userEvent: "input.type",
  })
  return true
}

/** Insert an opening character with its closing one, only where the pair cannot swallow following text. */
function insertPair(view: EditorView, opening: string): boolean {
  const closing = CLOSING_BY_OPENING[opening]
  if (!closing) return false
  const { state } = view
  const cursor = state.selection.main.head
  const nextCharacter = state.sliceDoc(cursor, cursor + 1)
  const previousCharacter = state.sliceDoc(cursor - 1, cursor)
  const isBacktickClosingCode = opening === "`" && (
    WORD_CHARACTER_PATTERN.test(previousCharacter) || previousCharacter === "`"
  )
  if (!PAIRS_BEFORE_PATTERN.test(nextCharacter) || isBacktickClosingCode) return false
  view.dispatch({
    changes: { from: cursor, insert: opening + closing },
    selection: { anchor: cursor + 1 },
    scrollIntoView: true,
    userEvent: "input.type",
  })
  return true
}
