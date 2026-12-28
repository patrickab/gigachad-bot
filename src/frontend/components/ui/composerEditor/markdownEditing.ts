// Typing aids for a markdown editor, all off inside code blocks: Shift+Enter and Tab edit lists, brackets and backticks
// close themselves, a typed mark wraps the selection. Each aid is one undo step.
import { EditorSelection, Prec, type EditorState, type Extension } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { syntaxTree } from "@codemirror/language"
import { insertNewlineAndIndent } from "@codemirror/commands"
import type { SyntaxNode } from "@lezer/common"
import { listEnter, listTab, type TextEdit } from "@gigachad/chat-ui"

const CLOSING_BY_OPENING: Record<string, string> = { "(": ")", "[": "]", "{": "}", "`": "`" }
const STEP_OVER_CHARACTERS = new Set([")", "]", "}", "`"])
const WRAP_CLOSING_BY_OPENING: Record<string, string> = {
  "`": "`", "$": "$", "(": ")", "[": "]", "{": "}", "*": "*", "_": "_",
}
const CODE_BLOCK_NODES = new Set(["FencedCode", "CodeBlock"])
const FENCE_START_PATTERN = /^(\s*)``$/
const PAIRS_BEFORE_PATTERN = /^$|^[\s)\]}`]/
const WORD_CHARACTER_PATTERN = /\w/

/** Needs a markdown language in the editor. */
export function markdownEditing(): Extension {
  return [
    Prec.high(keymap.of([
      { key: "Shift-Enter", run: continueListOrBreakLine },
      { key: "Tab", run: (view) => editList(view, (text, cursor) => listTab(text, cursor, false)) },
      { key: "Shift-Tab", run: (view) => editList(view, (text, cursor) => listTab(text, cursor, true)) },
    ])),
    EditorView.inputHandler.of(handleTypedCharacter),
  ]
}

function isInCodeBlock(state: EditorState, position: number): boolean {
  for (let node: SyntaxNode | null = syntaxTree(state).resolveInner(position, -1); node; node = node.parent) {
    if (CODE_BLOCK_NODES.has(node.name)) return true
  }
  return false
}

/** Starts the next item in a list, else a new line. */
export function continueListOrBreakLine(view: EditorView): boolean {
  return continueList(view) || insertNewlineAndIndent(view)
}

function continueList(view: EditorView): boolean {
  return editList(view, listEnter)
}

function editList(view: EditorView, rule: (text: string, cursor: number) => TextEdit | null): boolean {
  const { state } = view
  const cursor = state.selection.main
  const isSingleCursor = state.selection.ranges.length === 1 && cursor.empty
  if (!isSingleCursor || state.readOnly || isInCodeBlock(state, cursor.head)) return false
  const edit = rule(state.doc.toString(), cursor.head)
  if (!edit) return false
  const { from, to, insert, caret } = edit
  view.dispatch({ changes: { from, to, insert }, selection: { anchor: caret }, scrollIntoView: true, userEvent: "input" })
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

/** Completes the third backtick at the start of a line to a fenced block. */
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

/** Inserts an opening character with its closing one, unless text follows that belongs inside. */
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
