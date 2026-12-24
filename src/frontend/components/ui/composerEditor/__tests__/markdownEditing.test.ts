// Tests markdownEditing(): list continuation, pairing and step-over, the ``` fence, `$`, selection wrapping, undo.
// - Types through the editor's input handlers and presses keys through its keymap, as a user would
import { afterEach, describe, expect, it } from "vitest"
import { EditorSelection, EditorState } from "@codemirror/state"
import { EditorView, runScopeHandlers } from "@codemirror/view"
import { history, undo } from "@codemirror/commands"
import { markdown } from "@codemirror/lang-markdown"
import { markdownEditing } from "../markdownEditing"

const CURSOR = "|"
let view: EditorView | null = null

afterEach(() => {
  view?.destroy()
  view = null
})

/** Editor holding `document`, cursor at `|` or selection between two `|`. */
function editorWith(document: string): EditorView {
  const [before, selected, after] = document.split(CURSOR)
  const anchor = before.length
  const head = after === undefined ? anchor : anchor + selected.length
  const doc = before + selected + (after ?? "")
  const state = EditorState.create({
    doc,
    selection: EditorSelection.single(anchor, head),
    // The composer turns the markdown keymap off: markdownEditing() owns Shift+Enter
    extensions: [markdown({ addKeymap: false }), history(), markdownEditing()],
  })
  view = new EditorView({ state, parent: globalThis.document.body })
  return view
}

/** Document with `|` at the cursor, or `|` around a selection. */
function shown(editor: EditorView): string {
  const { from, to } = editor.state.selection.main
  const doc = editor.state.doc.toString()
  if (from === to) return doc.slice(0, from) + CURSOR + doc.slice(from)
  return doc.slice(0, from) + CURSOR + doc.slice(from, to) + CURSOR + doc.slice(to)
}

function type(editor: EditorView, text: string): void {
  for (const character of text) {
    const { from, to } = editor.state.selection.main
    const insertPlainly = () => editor.state.update({
      changes: { from, to, insert: character },
      selection: { anchor: from + 1 },
      userEvent: "input.type",
    })
    const isHandled = editor.state.facet(EditorView.inputHandler)
      .some(handler => handler(editor, from, to, character, insertPlainly))
    if (!isHandled) editor.dispatch(insertPlainly())
  }
}

function pressShiftEnter(editor: EditorView): void {
  runScopeHandlers(editor, new KeyboardEvent("keydown", { key: "Enter", shiftKey: true }), "editor")
}

describe("list continuation", () => {
  it.each([
    ["- one|", "- one\n- |"],
    ["* one|", "* one\n* |"],
    ["1. one|", "1. one\n2. |"],
    ["9. nine|", "9. nine\n10. |"],
    ["  - nested|", "  - nested\n  - |"],
    ["   3. nested|", "   3. nested\n   4. |"],
    ["- one\n- |", "- one\n|"],
    ["- one\n  2. |", "- one\n- |"],
    ["plain|", "plain\n|"],
    ["- one|two", "- one\n|two"],
    ["```\n- code|\n```", "```\n- code\n|\n```"],
    ["```\n- code|", "```\n- code\n|"],
  ])("Shift+Enter in %j gives %j", (before, after) => {
    const editor = editorWith(before)
    pressShiftEnter(editor)
    expect(shown(editor)).toBe(after)
  })
})

describe("pairing", () => {
  it.each([
    ["|", "(", "(|)"],
    ["|", "[", "[|]"],
    ["|", "{", "{|}"],
    ["|", "`", "`|`"],
    ["a |b", "(", "a (|b"],
    ["|", "(a)", "(a)|"],
    ["|", "[x]", "[x]|"],
    ["|", "{x}", "{x}|"],
    ["|", "`code`", "`code`|"],
    ["(|)", ")", "()|"],
    ["|", "$", "$|"],
    ["|", "$x$", "$x$|"],
  ])("typing %j then %j gives %j", (before, typed, after) => {
    const editor = editorWith(before)
    type(editor, typed)
    expect(shown(editor)).toBe(after)
  })
})

describe("code fence", () => {
  it.each([
    ["|", "```\n```"],
    ["text\n|", "text\n```\n```"],
    ["  |", "  ```\n  ```"],
  ])("three backticks in %j open a fenced block", (before, document) => {
    const editor = editorWith(before)
    type(editor, "```")
    expect(editor.state.doc.toString()).toBe(document)
    expect(editor.state.doc.toString()).not.toContain("````")
    const cursorLine = editor.state.doc.lineAt(editor.state.selection.main.head)
    expect(cursorLine.text.trim()).toBe("```")
    expect(editor.state.selection.main.head).toBe(cursorLine.to)
    expect(cursorLine.number).toBeLessThan(editor.state.doc.lines)
  })
})

describe("wrapping a selection", () => {
  it.each([
    ["`", "`", "`"],
    ["$", "$", "$"],
    ["(", "(", ")"],
    ["[", "[", "]"],
    ["{", "{", "}"],
    ["*", "*", "*"],
    ["_", "_", "_"],
  ])("typing %j wraps the selection", (typed, opening, closing) => {
    const editor = editorWith("say |hi| now")
    type(editor, typed)
    expect(shown(editor)).toBe(`say ${opening}|hi|${closing} now`)
  })
})

describe("undo", () => {
  it.each([
    ["a pairing", "a |", "("],
    ["a wrap", "a |b|", "*"],
  ])("one undo reverts %s whole", (_case, before, typed) => {
    const editor = editorWith(before)
    type(editor, typed)
    expect(shown(editor)).not.toBe(before)
    undo(editor)
    expect(shown(editor)).toBe(before)
  })
})
