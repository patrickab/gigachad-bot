// The draft editor of every composer: one CodeMirror 6 editor in markdown mode, controlled by its owner's draft string.
//
// - `value` is the document: an outside change (a restored draft, an insertion, dictation) replaces it, caret at the end,
//   outside the undo history and without echoing back through `onChange`; typed changes reach `onChange` with the caret
// - Composer keys run at `Prec.highest`, before every other binding: `onKeyDown` first (open menus and pickers),
//   then Enter (also Ctrl+Enter and Alt+Enter) submits, a free Escape blurs; Shift+Enter breaks the line (`markdownEditing`)
// - `onPaste` runs in the capture phase, before CodeMirror's own paste: preventing it takes the paste over
// - `MARKDOWN_DRAFT` (markdownDraft.ts) brings the markdown editing itself; `commandNames` feeds `composerCommandNames` through a compartment, so names loaded later recolour the draft
// - Shares `@codemirror/state` and `@codemirror/view` with `@jupyterlab/codemirror`: two copies in the bundle break extensions
"use client"

import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, useState, type ClipboardEvent } from "react"
import { Annotation, Compartment, EditorState, Prec, Transaction } from "@codemirror/state"
import { EditorView, keymap, placeholder as placeholderExtension } from "@codemirror/view"
import { composerCommandNames } from "./composerEditor/composerHighlighting"
import { MARKDOWN_DRAFT } from "./composerEditor/markdownDraft"

const MAX_HEIGHT_PX = 200
const NO_COMMAND_NAMES: readonly string[] = []

/** Marks the transaction that writes an outside `value` into the document, so it does not echo through `onChange`. */
const outsideValue = Annotation.define<boolean>()

const composerTheme = EditorView.theme({
  "&": { color: "inherit", backgroundColor: "transparent" },
  "&.cm-focused": { outline: "none" },
  ".cm-scroller": { fontFamily: "inherit", lineHeight: "inherit", maxHeight: `${MAX_HEIGHT_PX}px`, overflowY: "auto" },
  ".cm-content": { padding: "0", caretColor: "currentColor" },
  ".cm-line": { padding: "0" },
  ".cm-placeholder": { color: "var(--ink-faint)" },
})

/** What owners of the editor reach through its ref. */
export interface ComposerEditorHandle {
  focus: () => void
  blur: () => void
  /** Replace `from`-`to` with `insert` like typing would, caret at `caret`: `onChange` follows. */
  replace: (from: number, to: number, insert: string, caret: number) => void
}

/** What submitted the draft: Enter or Ctrl+Enter, or Alt+Enter. */
export type SubmitKey = "enter" | "altEnter"

interface ComposerEditorProps {
  value: string
  /** Typed changes, not outside `value` changes, with the caret's offset. */
  onChange: (value: string, caret: number) => void
  /** Enter, Ctrl+Enter and Alt+Enter, taken even when the owner then sends nothing, so they never insert a line. Not during an IME composition. */
  onSubmit: (key: SubmitKey) => void
  /** Runs before every other key binding, `true` takes the key, e.g. an open completion menu's arrows. */
  onKeyDown?: (event: KeyboardEvent) => boolean
  onPaste?: (event: ClipboardEvent<HTMLDivElement>) => void
  onBlur?: () => void
  label?: string
  placeholder?: string
  disabled?: boolean
  /** Names a `/<name>` command token is shown for, e.g. `compact` or `skill:review`; none without. */
  commandNames?: readonly string[]
}

/** A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`. */
export const ComposerEditor = forwardRef<ComposerEditorHandle, ComposerEditorProps>(function ComposerEditor(
  { value, onChange, onSubmit, onKeyDown, onPaste, onBlur, label, placeholder, disabled = false, commandNames = NO_COMMAND_NAMES },
  ref,
) {
  const hostRef = useRef<HTMLDivElement>(null)
  const viewRef = useRef<EditorView | null>(null)
  const [compartments] = useState(() => ({
    placeholder: new Compartment(),
    label: new Compartment(),
    editable: new Compartment(),
    commandNames: new Compartment(),
  }))
  // Handlers change every render, the editor reads the latest through these
  const callbacks = useRef({ onChange, onSubmit, onKeyDown })
  useLayoutEffect(() => { callbacks.current = { onChange, onSubmit, onKeyDown } })

  const placeholderConfig = placeholder ? placeholderExtension(placeholder) : []
  const labelConfig = label ? EditorView.contentAttributes.of({ "aria-label": label }) : []
  const editableConfig = [
    EditorView.editable.of(!disabled),
    EditorState.readOnly.of(disabled),
    disabled ? EditorView.contentAttributes.of({ "aria-disabled": "true" }) : [],
  ]
  const commandNamesConfig = composerCommandNames.of(commandNames)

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
        doc: value,
        selection: { anchor: value.length },
        extensions: [
          composerKeys,
          MARKDOWN_DRAFT,
          composerTheme,
          reportTyping,
          compartments.placeholder.of(placeholderConfig),
          compartments.label.of(labelConfig),
          compartments.editable.of(editableConfig),
          compartments.commandNames.of(commandNamesConfig),
        ],
      }),
    })
    viewRef.current = view
    return () => {
      view.destroy()
      viewRef.current = null
    }
    // Created once: later props reach the editor through the effects below
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
        compartments.placeholder.reconfigure(placeholderConfig),
        compartments.label.reconfigure(labelConfig),
        compartments.editable.reconfigure(editableConfig),
        compartments.commandNames.reconfigure(commandNamesConfig),
      ],
    })
    // The configs are rebuilt every render, their inputs are what changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
