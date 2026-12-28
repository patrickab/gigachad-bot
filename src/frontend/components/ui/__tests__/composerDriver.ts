// Test helpers that type into, read and press keys in a composer's draft editor as a user would.
import { act, fireEvent, screen } from "@testing-library/react"
import { EditorView } from "@codemirror/view"

export function composerEditor(name?: string): HTMLElement {
  return screen.getByRole("textbox", name === undefined ? undefined : { name })
}

function viewOf(editor: HTMLElement): EditorView {
  const view = EditorView.findFromDOM(editor)
  if (!view) throw new Error("Element is not inside a CodeMirror editor")
  return view
}

/** Replaces the whole draft as one user edit, without the typing aids of `typeKeys`. */
export function typeInto(editor: HTMLElement, text: string, caret = text.length): void {
  const view = viewOf(editor)
  act(() => {
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, selection: { anchor: caret }, userEvent: "input.type" })
  })
}

/** Types `text` key by key at the selection, typing aids such as pairing included. */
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

export function draftText(editor: HTMLElement): string {
  return viewOf(editor).state.doc.toString()
}

export function draftCaret(editor: HTMLElement): number {
  return viewOf(editor).state.selection.main.head
}

/** Presses `key`; true when nothing took it. */
export function pressKey(editor: HTMLElement, key: string, modifiers: { ctrlKey?: boolean; altKey?: boolean; shiftKey?: boolean } = {}): boolean {
  return fireEvent.keyDown(editor, { key, ...modifiers })
}

export function sendText(editor: HTMLElement, text: string, { altKey = false } = {}): void {
  typeInto(editor, text)
  pressKey(editor, "Enter", altKey ? { altKey } : {})
}
