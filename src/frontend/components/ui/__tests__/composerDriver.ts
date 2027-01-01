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

/** Replaces the whole draft as one user edit, without typing aids such as pairing. */
export function typeInto(editor: HTMLElement, text: string, caret = text.length): void {
  const view = viewOf(editor)
  act(() => {
    view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: text }, selection: { anchor: caret }, userEvent: "input.type" })
  })
}

/** Types `text` at the caret key by key, with no render between the keys; `then` follows at once. */
export function typeBurst(editor: HTMLElement, text: string, then?: () => void): void {
  const view = viewOf(editor)
  act(() => {
    for (const character of text) view.dispatch({ ...view.state.replaceSelection(character), userEvent: "input.type" })
    then?.()
  })
}

/** Presses the key of each character of `text`, `gapMs` apart by their time stamps, with no frame in between. */
export function typeKeys(editor: HTMLElement, text: string, gapMs: number): void {
  const view = viewOf(editor)
  const startMs = performance.now()
  act(() => {
    for (const [index, character] of [...text].entries()) {
      const press = new KeyboardEvent("keydown", { key: character, bubbles: true, cancelable: true })
      Object.defineProperty(press, "timeStamp", { value: startMs + index * gapMs })
      if (editor.dispatchEvent(press)) insertAsBrowser(view, character)
    }
  })
}

/** What the editor does once the browser has inserted a typed character, which jsdom does not. */
function insertAsBrowser(view: EditorView, character: string): void {
  const { from, to } = view.state.selection.main
  const insertion = () => view.state.update(view.state.replaceSelection(character), { userEvent: "input.type" })
  const isHandled = view.state.facet(EditorView.inputHandler).some((handle) => handle(view, from, to, character, insertion))
  if (!isHandled) view.dispatch(insertion())
}

/** An update the editor makes by itself, such as the one after parsing in the background. */
export function updateByItself(editor: HTMLElement): void {
  act(() => viewOf(editor).dispatch({}))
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
