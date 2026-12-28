// The browser code editor with inline AI edits: Ctrl+I on a selection opens an edit panel below its last line.
"use client"

import { useCallback, useEffectEvent, useLayoutEffect, useRef, useState, type ReactNode } from "react"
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
  children?: ReactNode
}

export function AssistedConsoleEditor({ value, onChange, language, model, placeholder, className, children }: AssistedConsoleEditorProps) {
  const [inlineEdit, setInlineEdit] = useState<InlineEditRequest | null>(null)
  const frameRef = useRef<HTMLDivElement>(null)
  const panelRef = useRef<HTMLDivElement>(null)

  // Keeps the scroll position, moved only as far as showing the selection and the panel takes
  const showSplit = useEffectEvent((edit: InlineEditRequest) => {
    const frame = frameRef.current
    if (!frame) return
    frame.scrollTop = edit.scrollTop
    const linesBeforeSelection = value.substring(0, edit.start).split("\n").length - 1
    frame.querySelectorAll(".shiki-wrapper .line")[linesBeforeSelection]?.scrollIntoView({ block: "nearest" })
    panelRef.current?.scrollIntoView({ block: "nearest" })
  })
  // A layout effect runs before the panel focuses its input: the browser would centre an input out of view and push a
  // tall selection out at the top
  useLayoutEffect(() => {
    if (inlineEdit) showSplit(inlineEdit)
  }, [inlineEdit])

  const handleInlineApply = useCallback((replacement: string) => {
    if (!inlineEdit) return
    onChange(value.substring(0, inlineEdit.start) + replacement + value.substring(inlineEdit.end))
    setInlineEdit(null)
  }, [inlineEdit, value, onChange])

  const split = inlineEdit && model ? splitAfterSelection(value, inlineEdit) : null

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

/** Splits at the newline ending the selection's last line; `bottom` is null when no line follows. */
function splitAfterSelection(text: string, selection: InlineEditRequest): { top: string; bottom: string | null } {
  // From the last selected character: a selection that includes its line's newline does not reach into the next line
  const newline = text.indexOf("\n", selection.end - 1)
  if (newline === -1) return { top: text, bottom: null }
  return { top: text.substring(0, newline), bottom: text.substring(newline + 1) }
}
