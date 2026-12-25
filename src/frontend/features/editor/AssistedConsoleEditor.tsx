/**
 * The browser code editor with inline AI edits: Ctrl+I on a selection opens an edit panel right below the selection's last line.
 *
 * - While the panel is open the text is two read-only `ConsoleEditor`s as high as their text, in one scrolling frame
 * - The frame's scrollbar narrows the text and rewraps it, so no pixel position from before the split holds after it
 */
"use client"

import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from "react"
import { cn } from "@/lib/utils"
import { ConsoleEditor, type InlineEditRequest } from "./ConsoleEditor"
import { InlineEditPanel } from "./EditorSidebar"

interface AssistedConsoleEditorProps {
  value: string
  onChange: (value: string) => void
  language: string
  /** Enables Ctrl+I inline AI edits; omitted means plain editing. */
  model?: string
  placeholder?: string
  className?: string
  /** Rendered inside the editor frame, before the editor (e.g. floating pills). */
  children?: ReactNode
}

/** `ConsoleEditor` plus Ctrl+I inline AI edit: the value splits after the selection's line around an edit panel. */
export function AssistedConsoleEditor({ value, onChange, language, model, placeholder, className, children }: AssistedConsoleEditorProps) {
  const [inlineEdit, setInlineEdit] = useState<InlineEditRequest | null>(null)
  const frameRef = useRef<HTMLDivElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)

  // Keep the scroll position, moved only as far as showing the selection and the panel takes. Runs before the panel focuses
  // its input: the browser would centre an input out of view and push a tall selection out at the top
  useLayoutEffect(() => {
    const frame = frameRef.current
    if (!inlineEdit || !frame) return
    frame.scrollTop = inlineEdit.scrollTop
    const linesBeforeSelection = value.substring(0, inlineEdit.start).split("\n").length - 1
    frame.querySelectorAll(".shiki-wrapper .line")[linesBeforeSelection]?.scrollIntoView({ block: "nearest" })
    panelRef.current?.scrollIntoView({ block: "nearest" })
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only opening the panel scrolls, not a value changing under it
  }, [inlineEdit])

  const handleInlineApply = useCallback((replacement: string) => {
    if (!inlineEdit) return
    onChange(value.substring(0, inlineEdit.start) + replacement + value.substring(inlineEdit.end))
    setInlineEdit(null)
  }, [inlineEdit, value, onChange])

  const split = inlineEdit && model ? splitAfterSelection(value, inlineEdit) : null

  // While splitting, the frame is a plain scroll viewport so the whole value scrolls with the panel inline
  return (
    <div ref={frameRef} className={cn("relative flex-1 min-h-0", split ? "overflow-y-auto" : "flex flex-col", className)}>
      {children}
      {inlineEdit && model && split ? (
        <>
          <ConsoleEditor value={split.top} onChange={() => {}} language={language} readOnly fitContent />
          <div ref={panelRef}>
            <InlineEditPanel
              selectedText={inlineEdit.text}
              model={model}
              onApply={handleInlineApply}
              onClose={() => setInlineEdit(null)}
            />
          </div>
          {split.bottom !== null && (
            <div className="pb-4">
              <ConsoleEditor value={split.bottom} onChange={() => {}} language={language} placeholder="" startLineNumber={split.top.split("\n").length + 1} readOnly fitContent />
            </div>
          )}
        </>
      ) : (
        <ConsoleEditor value={value} onChange={onChange} language={language} placeholder={placeholder} onInlineEdit={model ? setInlineEdit : undefined} />
      )}
    </div>
  )
}

/** Split `text` at the newline ending the selection's last line, which neither part keeps. `bottom` is null when no line follows. */
function splitAfterSelection(text: string, selection: InlineEditRequest): { top: string; bottom: string | null } {
  // From the last selected character: a selection that includes its line's newline does not reach into the next line
  const newline = text.indexOf("\n", selection.end - 1)
  if (newline === -1) return { top: text, bottom: null }
  return { top: text.substring(0, newline), bottom: text.substring(newline + 1) }
}
