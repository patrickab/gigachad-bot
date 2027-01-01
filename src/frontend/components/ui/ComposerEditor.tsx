// The draft editor of every composer: a markdown text field controlled by its owner's draft string.
"use client"

import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, type ClipboardEvent } from "react"
// Only one copy of `@codemirror/state` and `@codemirror/view` may be loaded, the notebook's `@jupyterlab/codemirror` included:
// they check extensions with `instanceof`, which refuses those of a second copy
import { Annotation, Compartment, EditorState, Prec, Transaction } from "@codemirror/state"
import { EditorView, keymap, placeholder as placeholderExtension } from "@codemirror/view"
import { composerCommandNames } from "./composerEditor/composerHighlighting"
import { MARKDOWN_DRAFT } from "./composerEditor/markdownDraft"
import { reportedTyping, TypingBurst } from "./composerEditor/typingBurst"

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
  /** Shows `text` at once, as a new `value` would. For an owner whose `value` lags behind fast typing. */
  show: (text: string) => void
}

/** The key that submitted the draft. */
export type SubmitKey = "enter" | "ctrlEnter" | "altEnter"

interface ComposerEditorProps {
  /** A value other than the shown text replaces it, with the caret at the end and no undo step. */
  value: string
  /** Runs for the user's changes only, with the caret's offset. */
  onChange: (value: string, caret: number) => void
  /** Enter, Ctrl+Enter or Alt+Enter outside an IME composition. They never insert a line, Shift+Enter does. */
  onSubmit: (key: SubmitKey) => void
  /** Runs before the editor's own keys, `true` takes the key, e.g. an open completion menu's arrows. Not for the characters of a burst. */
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

/** Replaces another text than `text`, with the caret at the end and no undo step. */
function showOutsideValue(burst: TypingBurst, text: string) {
  if (burst.state.doc.toString() === text) return
  burst.draw()
  const { view } = burst
  view.dispatch({
    changes: { from: 0, to: view.state.doc.length, insert: text },
    selection: { anchor: text.length },
    annotations: [outsideValue.of(true), Transaction.addToHistory.of(false)],
  })
}

/** A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history. */
export const ComposerEditor = forwardRef<ComposerEditorHandle, ComposerEditorProps>(function ComposerEditor(
  { value, onChange, onSubmit, onKeyDown, onPaste, onBlur, label, placeholder, disabled = false, commandNames = NO_COMMAND_NAMES },
  ref,
) {
  const hostRef = useRef<HTMLDivElement>(null)
  const burstRef = useRef<TypingBurst | null>(null)
  const callbacks = useRef({ onChange, onSubmit, onKeyDown })
  useLayoutEffect(() => { callbacks.current = { onChange, onSubmit, onKeyDown } })

  // Creates the editor empty, the effects after it fill in the props: it must stay the first of them
  useLayoutEffect(() => {
    const submitBy = (key: SubmitKey) => (view: EditorView) => {
      if (view.composing) return false
      callbacks.current.onSubmit(key)
      return true
    }
    const drawBurst = () => burst.draw()
    const composerKeys = Prec.highest([
      EditorView.domEventObservers({ beforeinput: drawBurst, mousedown: drawBurst, paste: drawBurst, drop: drawBurst }),
      EditorView.domEventHandlers({ keydown: (event) => burst.takeKey(event) || (callbacks.current.onKeyDown?.(event) ?? false) }),
      keymap.of([
        { key: "Enter", run: submitBy("enter") },
        { key: "Ctrl-Enter", run: submitBy("ctrlEnter") },
        { key: "Alt-Enter", run: submitBy("altEnter") },
        { key: "Escape", run: (view) => { view.contentDOM.blur(); return true } },
      ]),
    ])
    const report = (state: EditorState) => callbacks.current.onChange(state.doc.toString(), state.selection.main.head)
    const reportTyping = EditorView.updateListener.of((update) => {
      const isKnownToOwner = update.transactions.some((transaction) => transaction.annotation(outsideValue) || transaction.annotation(reportedTyping))
      if (update.docChanged && !isKnownToOwner) report(update.state)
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
    const burst = new TypingBurst(view, report)
    burstRef.current = burst
    return () => {
      burst.cancelFrame()
      view.destroy()
      burstRef.current = null
    }
  }, [])

  useLayoutEffect(() => {
    if (burstRef.current) showOutsideValue(burstRef.current, value)
  }, [value])

  useLayoutEffect(() => {
    burstRef.current?.draw()
    burstRef.current?.view.dispatch({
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
    focus: () => burstRef.current?.view.focus(),
    blur: () => burstRef.current?.view.contentDOM.blur(),
    replace: (from, to, insert, caret) => {
      burstRef.current?.draw()
      burstRef.current?.view.dispatch({ changes: { from, to, insert }, selection: { anchor: caret }, userEvent: "input.complete" })
    },
    show: (text) => {
      if (burstRef.current) showOutsideValue(burstRef.current, text)
    },
  }), [])

  return <div ref={hostRef} onPasteCapture={onPaste} onBlur={onBlur} className="w-full text-sm leading-6 text-ink-muted" />
})
