// The draft editor of every composer: one CodeMirror 6 editor in markdown mode, controlled by its owner's draft string.
//
// - `value` is the document: an outside change (a restored draft, an insertion, dictation) replaces it, caret at the end,
//   outside the undo history and without echoing back through `onChange`; typed changes reach `onChange` with the caret
// - Composer keys run at `Prec.highest`, before every other binding: `onKeyDown` first (open menus and pickers),
//   then Enter (also Ctrl+Enter and Alt+Enter) submits, a free Escape blurs; Shift+Enter breaks the line (`markdownEditing`)
// - `onPaste` runs in the capture phase, before CodeMirror's own paste: preventing it takes the paste over
// - Code fences highlight the languages of `CODE_LANGUAGES`, each package loaded on its first fence
// - `COMPOSER_EXTENSIONS` adds list and pair editing (`markdownEditing`, `Prec.high`, below the composer keys), highlighting
//   and live math; `commandNames` feeds `composerCommandNames` through a compartment, so names loaded later recolour the draft
// - Shares `@codemirror/state` and `@codemirror/view` with `@jupyterlab/codemirror`: two copies in the bundle break extensions
"use client"

import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, useState, type ClipboardEvent } from "react"
import { defaultKeymap, history, historyKeymap } from "@codemirror/commands"
import { markdown, markdownLanguage } from "@codemirror/lang-markdown"
import { LanguageDescription, type LanguageSupport } from "@codemirror/language"
import { Annotation, Compartment, EditorState, Prec, Transaction, type Extension } from "@codemirror/state"
import { EditorView, keymap, placeholder as placeholderExtension } from "@codemirror/view"
import { composerCommandNames, composerHighlighting } from "./composerEditor/composerHighlighting"
import { liveMath } from "./composerEditor/liveMath"
import { markdownEditing } from "./composerEditor/markdownEditing"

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

/** A code-fence language, matched by its name, an alias or a file extension, its package loaded on first use. */
function codeLanguage(name: string, alias: string[], extensions: string[], load: () => Promise<LanguageSupport>): LanguageDescription {
  return LanguageDescription.of({ name, alias, extensions, load })
}

const CODE_LANGUAGES: LanguageDescription[] = [
  codeLanguage("JavaScript", ["js", "javascript", "node"], ["js", "mjs", "cjs"], () => import("@codemirror/lang-javascript").then((module) => module.javascript())),
  codeLanguage("TypeScript", ["ts", "typescript"], ["ts", "mts", "cts"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ typescript: true }))),
  codeLanguage("JSX", ["jsx"], ["jsx"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ jsx: true }))),
  codeLanguage("TSX", ["tsx"], ["tsx"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ jsx: true, typescript: true }))),
  codeLanguage("Python", ["py", "python"], ["py", "pyi"], () => import("@codemirror/lang-python").then((module) => module.python())),
  codeLanguage("JSON", ["json"], ["json"], () => import("@codemirror/lang-json").then((module) => module.json())),
  codeLanguage("HTML", ["html", "htm"], ["html", "htm"], () => import("@codemirror/lang-html").then((module) => module.html())),
  codeLanguage("CSS", ["css"], ["css"], () => import("@codemirror/lang-css").then((module) => module.css())),
  codeLanguage("SQL", ["sql"], ["sql"], () => import("@codemirror/lang-sql").then((module) => module.sql())),
  codeLanguage("XML", ["xml", "svg"], ["xml", "svg"], () => import("@codemirror/lang-xml").then((module) => module.xml())),
  codeLanguage("Rust", ["rust", "rs"], ["rs"], () => import("@codemirror/lang-rust").then((module) => module.rust())),
  codeLanguage("Java", ["java"], ["java"], () => import("@codemirror/lang-java").then((module) => module.java())),
  codeLanguage("C++", ["c", "cpp", "c++", "h", "hpp"], ["c", "h", "cpp", "cc", "hpp"], () => import("@codemirror/lang-cpp").then((module) => module.cpp())),
  codeLanguage("PHP", ["php"], ["php"], () => import("@codemirror/lang-php").then((module) => module.php())),
]

/** Editing behaviour every composer shares. */
const COMPOSER_EXTENSIONS: Extension[] = [
  // Without its keymap: `markdownEditing()` owns Shift+Enter in lists
  markdown({ base: markdownLanguage, codeLanguages: CODE_LANGUAGES, addKeymap: false }),
  // Grammarly rewrites the editor's DOM behind CodeMirror's back
  EditorView.contentAttributes.of({ "data-gramm": "false", "data-gramm_editor": "false", "data-enable-grammarly": "false" }),
  history(),
  markdownEditing(),
  composerHighlighting(),
  liveMath(),
  keymap.of([...defaultKeymap, ...historyKeymap]),
  EditorView.lineWrapping,
  composerTheme,
]

/** What owners of the editor reach through its ref. */
export interface ComposerEditorHandle {
  focus: () => void
  blur: () => void
  /** Replace `from`-`to` with `insert` like typing would, caret at `caret`: `onChange` follows. */
  replace: (from: number, to: number, insert: string, caret: number) => void
}

interface ComposerEditorProps {
  value: string
  /** Typed changes, not outside `value` changes, with the caret's offset. */
  onChange: (value: string, caret: number) => void
  /** Enter, Ctrl+Enter and Alt+Enter, taken even when the owner then sends nothing, so they never insert a line. Not during an IME composition. */
  onSubmit: () => void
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
    const submit = (view: EditorView) => {
      if (view.composing) return false
      callbacks.current.onSubmit()
      return true
    }
    const composerKeys = Prec.highest([
      EditorView.domEventHandlers({ keydown: (event) => callbacks.current.onKeyDown?.(event) ?? false }),
      keymap.of([
        { key: "Enter", run: submit },
        { key: "Ctrl-Enter", run: submit },
        { key: "Alt-Enter", run: submit },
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
          COMPOSER_EXTENSIONS,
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
