// A plain browser code editor with syntax highlighting and line numbers.
"use client"

import { Component, useCallback, useLayoutEffect, useRef, type CSSProperties, type RefObject } from "react"
import { cn, isModKey } from "@/lib/utils"
import { handleListKey, useHighlightedHtml } from "@gigachad/chat-ui"

const PADDING_PX = 16
const DIGIT_WIDTH_PX = 8
const GUTTER_PADDING_PX = 16

const MONO_FONT = "var(--font-mono), 'JetBrains Mono', ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"

/** A Ctrl/Cmd+I selection; `scrollTop` is how far the editor was scrolled. */
export interface InlineEditRequest {
  text: string
  start: number
  end: number
  scrollTop: number
}

/** Where `offset` of `before` lies in `after`, which replaced one stretch of it. */
function movedOffset(offset: number, before: string, after: string): number {
  const shorter = Math.min(before.length, after.length)
  let prefix = 0
  while (prefix < shorter && before[prefix] === after[prefix]) prefix++
  if (offset <= prefix) return offset
  let suffix = 0
  while (suffix < shorter - prefix && before[before.length - 1 - suffix] === after[after.length - 1 - suffix]) suffix++
  if (offset >= before.length - suffix) return offset + after.length - before.length
  return Math.min(offset, after.length - suffix)
}

interface CaretKeeperProps { textarea: RefObject<HTMLTextAreaElement | null>; value: string }
interface CaretSnapshot { text: string; start: number; end: number; scrollTop: number }

/** Keeps selection and scroll where they are when a text from outside replaces the shown one: the browser moves the caret to the end. A class, as only it can read the textarea before React writes to it. */
class CaretKeeper extends Component<CaretKeeperProps> {
  getSnapshotBeforeUpdate(): CaretSnapshot | null {
    const textarea = this.props.textarea.current
    // What the user typed stands in the textarea already
    if (!textarea || textarea.value === this.props.value) return null
    return { text: textarea.value, start: textarea.selectionStart, end: textarea.selectionEnd, scrollTop: textarea.scrollTop }
  }

  componentDidUpdate(_props: CaretKeeperProps, _state: unknown, before: CaretSnapshot | null) {
    const textarea = this.props.textarea.current
    if (!before || !textarea) return
    const { value } = this.props
    textarea.setSelectionRange(movedOffset(before.start, before.text, value), movedOffset(before.end, before.text, value))
    textarea.scrollTop = before.scrollTop
  }

  render() {
    return null
  }
}

interface ConsoleEditorProps {
  value: string
  onChange: (value: string) => void
  language: string
  label?: string
  placeholder?: string
  readOnly?: boolean
  startLineNumber?: number
  /** Grow to the text's full height, without bottom padding, instead of scrolling inside the parent's height. */
  fitContent?: boolean
  onInlineEdit?: (request: InlineEditRequest) => void
}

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
  const gutterWidth = Math.max(2, String(lastLineNumber).length) * DIGIT_WIDTH_PX + GUTTER_PADDING_PX

  const highlightedHtml = useHighlightedHtml(value, language)

  const syncScroll = useCallback(() => {
    const ta = textareaRef.current
    const bd = backdropRef.current
    if (ta && bd) { bd.scrollTop = ta.scrollTop; bd.scrollLeft = ta.scrollLeft }
  }, [])

  // Highlighting lags behind typing: until it arrives, the backdrop can be too short to follow the textarea to its end
  useLayoutEffect(syncScroll, [syncScroll, highlightedHtml])

  // Textarea and backdrop must share font, padding, wrapping and width, else the caret drifts from the visible text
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
      <CaretKeeper textarea={textareaRef} value={value} />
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
