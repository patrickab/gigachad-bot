/**
 * Bare browser code editor: a transparent textarea over a highlighted backdrop that shows the text and its line numbers.
 *
 * - Each number is a CSS counter on its line's element (`.shiki-wrapper .line` in `globals.css`), so wrapping cannot shift it
 * - Textarea and backdrop must share font, padding, wrapping and width, else the caret drifts from the visible text
 * - `AssistedConsoleEditor` adds the inline AI edit
 */
"use client"

import { useCallback, useLayoutEffect, useRef, type CSSProperties } from "react"
import { cn, isModKey } from "@/lib/utils"
import { handleListKey, useHighlightedHtml } from "@gigachad/chat-ui"

const PADDING_PX = 16

const MONO_FONT = "var(--font-mono), 'JetBrains Mono', ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

/** A Ctrl/Cmd+I selection: its text and offsets, and how far the editor was scrolled. */
export interface InlineEditRequest {
  text: string
  start: number
  end: number
  scrollTop: number
}

interface ConsoleEditorProps {
  value: string
  onChange: (value: string) => void
  language: string
  /** The text field's name for assistive technology. */
  label?: string
  placeholder?: string
  readOnly?: boolean
  startLineNumber?: number
  /** Grow to the text's full height, without bottom padding, instead of scrolling inside the parent's height. */
  fitContent?: boolean
  /** Fired on Ctrl/Cmd+I with a non-empty selection. */
  onInlineEdit?: (request: InlineEditRequest) => void
}

/** Code editor made of a transparent textarea over a Shiki-highlighted backdrop with line numbers. */
export function ConsoleEditor({
  value,
  onChange,
  language,
  label,
  placeholder = "Waiting for output...",
  readOnly = false,
  startLineNumber = 1,
  fitContent = false,
  onInlineEdit,
}: ConsoleEditorProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null)
  const backdropRef = useRef<HTMLDivElement>(null)

  const lines = value.split("\n")
  const lastLineNumber = startLineNumber + lines.length - 1
  const gutterWidth = Math.max(2, String(lastLineNumber).length) * 8 + 16  // px

  const highlightedHtml = useHighlightedHtml(value, language)

  const syncScroll = useCallback(() => {
    const ta = textareaRef.current
    const bd = backdropRef.current
    if (ta && bd) { bd.scrollTop = ta.scrollTop; bd.scrollLeft = ta.scrollLeft }
  }, [])

  // Highlighting lags behind typing: until it arrives, the backdrop can be too short to follow the textarea to its end
  useLayoutEffect(syncScroll, [syncScroll, highlightedHtml])

  const textLayout: CSSProperties = {
    fontSize: "0.75rem",
    lineHeight: "1.625",
    fontFamily: MONO_FONT,
    paddingTop: PADDING_PX,
    paddingRight: PADDING_PX,
    paddingBottom: fitContent ? 0 : PADDING_PX,
    paddingLeft: gutterWidth + PADDING_PX,
  }
  const backdropStyle: CSSProperties = { ...textLayout, counterReset: `console-line ${startLineNumber - 1}` }

  return (
    <div className="relative flex-1 min-h-0">
      {/* Gutter strip behind the line numbers, which the backdrop draws */}
      <div
        className="absolute left-0 top-0 bottom-0 pointer-events-none border-r border-divider/30 bg-paper"
        style={{ width: gutterWidth }}
      />
      {/* Highlighted backdrop */}
      <div
        ref={backdropRef}
        className={cn("overflow-hidden pointer-events-none select-none", fitContent ? "relative" : "absolute inset-0")}
        aria-hidden
      >
        {highlightedHtml ? (
          <div
            className="shiki-wrapper min-h-full"
            style={backdropStyle}
            dangerouslySetInnerHTML={{ __html: highlightedHtml }}
          />
        ) : (
          // Shiki's markup without its colours, so the layout stays when highlighting arrives
          <div className="shiki-wrapper min-h-full text-ink-faint" style={backdropStyle}>
            <pre className="shiki">
              <code>{lines.map((line, index) => <span key={index} className="line">{line}</span>)}</code>
            </pre>
          </div>
        )}
      </div>
      {/* Transparent textarea on top */}
      <textarea
        ref={textareaRef}
        aria-label={label}
        className={cn(
          "console-textarea h-full w-full resize-none bg-transparent text-transparent caret-ink outline-none placeholder:text-ink-faint whitespace-pre-wrap break-words",
          fitContent ? "absolute inset-0 overflow-hidden" : "relative overflow-auto",
        )}
        style={textLayout}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onScroll={syncScroll}
        onKeyDown={(e) => {
          if (language === "markdown" && handleListKey(e)) return
          if (isModKey(e) && e.key === "i") {
            const ta = textareaRef.current
            if (ta && ta.selectionStart !== ta.selectionEnd && onInlineEdit) {
              e.preventDefault()
              onInlineEdit({ text: ta.value.substring(ta.selectionStart, ta.selectionEnd), start: ta.selectionStart, end: ta.selectionEnd, scrollTop: ta.scrollTop })
            }
          }
        }}
        placeholder={placeholder}
        spellCheck={false}
        readOnly={readOnly}
      />
    </div>
  )
}
