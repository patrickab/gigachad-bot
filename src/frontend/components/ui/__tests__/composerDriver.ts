// Test helpers that type into, read and key a composer's CodeMirror editor (`ComposerEditor`), shared by every composer test.
// Its content element is the `textbox`; typing goes through the editor's view as a user edit, so the owner's `onChange` runs.
import { act, fireEvent, screen } from "@testing-library/react"
import { EditorView } from "@codemirror/view"

/** The composer's editable element, by accessible name when given, e.g. `composerEditor("Message")`. */
export function composerEditor(name?: string): HTMLElement {
  return screen.getByRole("textbox", name === undefined ? undefined : { name })
}

function viewOf(editor: HTMLElement): EditorView {
  const view = EditorView.findFromDOM(editor)
  if (!view) throw new Error("Element is not inside a CodeMirror editor")
  return view
}

/** Replace the whole draft with `text` as typed, caret at `caret` (default: the end). */
export function typeInto(editor: HTMLElement, text: string, caret = text.length): void {
  const view = viewOf(editor)
  act(() => {
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, selection: { anchor: caret }, userEvent: "input.type" })
  })
}

/** Type `text` key by key at the selection through the editor's input handlers, as a user would (pairing, wrapping, fences). */
export function typeKeys(editor: HTMLElement, text: string): void {
  const view = viewOf(editor)
  act(() => {
    for (const character of text) {
      const { from, to } = view.state.selection.main
      const insertPlainly = () => view.state.update({ changes: { from, to, insert: character }, selection: { anchor: from + 1 }, userEvent: "input.type" })
      const isHandled = view.state.facet(EditorView.inputHandler).some((handler) => handler(view, from, to, character, insertPlainly))
      if (!isHandled) view.dispatch(insertPlainly())
    }
  })
}

/** Select `from`-`to` of the draft. */
export function selectRange(editor: HTMLElement, from: number, to: number): void {
  const view = viewOf(editor)
  act(() => view.dispatch({ selection: { anchor: from, head: to } }))
}

/** The draft as the editor holds it. */
export function draftText(editor: HTMLElement): string {
  return viewOf(editor).state.doc.toString()
}

/** The caret's offset in the draft. */
export function draftCaret(editor: HTMLElement): number {
  return viewOf(editor).state.selection.main.head
}

/** Press `key` in the editor; `true` when nothing took it (its default was not prevented). */
export function pressKey(editor: HTMLElement, key: string, modifiers: { ctrlKey?: boolean; altKey?: boolean; shiftKey?: boolean } = {}): boolean {
  return fireEvent.keyDown(editor, { key, ...modifiers })
}

/** Type `text` and send it with Ctrl+Enter (or Alt+Enter with `altKey`). */
export function sendText(editor: HTMLElement, text: string, { altKey = false } = {}): void {
  typeInto(editor, text)
  pressKey(editor, "Enter", altKey ? { altKey } : { ctrlKey: true })
}
