// The draft editor of every composer: a markdown text field controlled by its owner's draft string.
"use client"

import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, type ClipboardEvent } from "react"
// Only one copy of `@codemirror/state` and `@codemirror/view` may be loaded, the notebook's `@jupyterlab/codemirror` included:
// they check extensions with `instanceof`, which refuses those of a second copy
import { Annotation, Compartment, EditorState, Prec, Transaction } from "@codemirror/state"
import { EditorView, keymap, placeholder as placeholderExtension } from "@codemirror/view"
import { composerCommandNames } from "./composerEditor/composerHighlighting"
import { MARKDOWN_DRAFT } from "./composerEditor/markdownDraft"

const MAX_HEIGHT_PX = 200
const NO_COMMAND_NAMES: readonly string[] = []

/** Marks a change that comes from the owner's `value`, not from the user. */
const outsideValue = Annotation.define<boolean>()

const PLACEHOLDER = new Compartment()
const LABEL = new Compartment()
const EDITABLE = new Compartment()
const COMMAND_NAMES = new Compartment()

const composerTheme = EditorView.theme({
  "&": { color: "inherit", backgroundColor: "transparent" },
  "&.cm-focused": { outline: "none" },
  ".cm-scroller": { fontFamily: "inherit", lineHeight: "inherit", maxHeight: `${MAX_HEIGHT_PX}px`, overflowY: "auto" },
  ".cm-content": { padding: "0", caretColor: "currentColor" },
  ".cm-line": { padding: "0" },
  ".cm-placeholder": { color: "var(--ink-faint)" },
})

export interface ComposerEditorHandle {
  focus: () => void
  blur: () => void
  /** Replaces `from`-`to` as if typed: `onChange` follows and undo takes it back. */
  replace: (from: number, to: number, insert: string, caret: number) => void
}

/** What submitted the draft: Enter or Ctrl+Enter, or Alt+Enter. */
export type SubmitKey = "enter" | "altEnter"

interface ComposerEditorProps {
  /** A value other than the shown text replaces it, with the caret at the end and no undo step. */
  value: string
  /** Runs for the user's changes only, with the caret's offset. */
  onChange: (value: string, caret: number) => void
  /** Enter, Ctrl+Enter or Alt+Enter outside an IME composition. They never insert a line, Shift+Enter does. */
  onSubmit: (key: SubmitKey) => void
  /** Runs before the editor's own keys, `true` takes the key, e.g. an open completion menu's arrows. */
  onKeyDown?: (event: KeyboardEvent) => boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLDivElement>) => void
  onBlur?: () => void
  label?: string
  placeholder?: string
  disabled?: boolean
  /** What `/<name>` is highlighted for, e.g. `compact` or `skill:review`. */
  commandNames?: readonly string[]
}

/** A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history. */
export const ComposerEditor = forwardRef<ComposerEditorHandle, ComposerEditorProps>(function ComposerEditor(
  { value, onChange, onSubmit, onKeyDown, onPaste, onBlur, label, placeholder, disabled = false, commandNames = NO_COMMAND_NAMES },
  ref,
) {
  const hostRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<EditorView | null>(null)
  const callbacks = useRef({ onChange, onSubmit, onKeyDown })
  useLayoutEffect(() => { callbacks.current = { onChange, onSubmit, onKeyDown } })

  // Creates the editor empty, the effects after it fill in the props: it must stay the first of them
  useLayoutEffect(() => {
    const submitBy = (key: SubmitKey) => (view: EditorView) => {
      if (view.composing) return false
      callbacks.current.onSubmit(key)
      return true
    }
    const composerKeys = Prec.highest([
      EditorView.domEventHandlers({ keydown: (event) => callbacks.current.onKeyDown?.(event) ?? false }),
      keymap.of([
        { key: "Enter", run: submitBy("enter") },
        { key: "Ctrl-Enter", run: submitBy("enter") },
        { key: "Alt-Enter", run: submitBy("altEnter") },
        { key: "Escape", run: (view) => { view.contentDOM.blur(); return true } },
      ]),
    ])
    const reportTyping = EditorView.updateListener.of((update) => {
      const isTyped = update.docChanged && !update.transactions.some((transaction) => transaction.annotation(outsideValue))
      if (isTyped) callbacks.current.onChange(update.state.doc.toString(), update.state.selection.main.head)
    })
    const view = new EditorView({
      parent: hostRef.current!,
      state: EditorState.create({
        extensions: [
          composerKeys,
          MARKDOWN_DRAFT,
          composerTheme,
          reportTyping,
          PLACEHOLDER.of([]),
          LABEL.of([]),
          EDITABLE.of([]),
          COMMAND_NAMES.of([]),
        ],
      }),
    })
    viewRef.current = view
    return () => {
      view.destroy()
      viewRef.current = null
    }
  }, [])

  useLayoutEffect(() => {
    const view = viewRef.current
    if (!view || view.state.doc.toString() === value) return
    view.dispatch({
      changes: { from: 0, to: view.state.doc.length, insert: value },
      selection: { anchor: value.length },
      annotations: [outsideValue.of(true), Transaction.addToHistory.of(false)],
    })
  }, [value])

  useLayoutEffect(() => {
    viewRef.current?.dispatch({
      effects: [
        PLACEHOLDER.reconfigure(placeholder ? placeholderExtension(placeholder) : []),
        LABEL.reconfigure(label ? EditorView.contentAttributes.of({ "aria-label": label }) : []),
        EDITABLE.reconfigure([
          EditorView.editable.of(!disabled),
          EditorState.readOnly.of(disabled),
          disabled ? EditorView.contentAttributes.of({ "aria-disabled": "true" }) : [],
        ]),
        COMMAND_NAMES.reconfigure(composerCommandNames.of(commandNames)),
      ],
    })
  }, [placeholder, label, disabled, commandNames])

  useImperativeHandle(ref, () => ({
    focus: () => viewRef.current?.focus(),
    blur: () => viewRef.current?.contentDOM.blur(),
    replace: (from, to, insert, caret) => {
      viewRef.current?.dispatch({ changes: { from, to, insert }, selection: { anchor: caret }, userEvent: "input.complete" })
    },
  }), [])

  return <div ref={hostRef} onPasteCapture={onPaste} onBlur={onBlur} className="w-full text-sm leading-6 text-ink-muted" />
})
