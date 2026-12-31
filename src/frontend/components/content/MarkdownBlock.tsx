// Markdown shown as its source, in the code block of the chat.
"use client"

import type { MouseEvent } from "react"
import { CodeBlock } from "@gigachad/chat-ui"
import { useThemeName } from "@/hooks/useThemeName"
import "@gigachad/chat-ui/code.css"

/** 0-based number of the line under the pointer; null beside the lines. */
function lineAt(event: MouseEvent<HTMLElement>): number | null {
  const line = event.target instanceof Element ? event.target.closest(".line") : null
  return line && [...event.currentTarget.querySelectorAll(".line")].indexOf(line)
}

const isSelectingText = () => window.getSelection()?.isCollapsed === false

/** `onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts. */
export function MarkdownBlock({ text, onOpenLine, isLineOpenable = () => false }: {
  text: string
  onOpenLine?: (line: number) => void
  isLineOpenable?: (line: number) => boolean
}) {
  const openableLineAt = (event: MouseEvent<HTMLElement>) => {
    const line = lineAt(event)
    return line !== null && isLineOpenable(line) ? line : null
  }
  const openLine = (event: MouseEvent<HTMLElement>) => {
    const line = openableLineAt(event)
    if (line !== null && !isSelectingText()) onOpenLine?.(line)
  }
  const showPointer = (event: MouseEvent<HTMLElement>) => {
    event.currentTarget.style.cursor = openableLineAt(event) === null ? "" : "pointer"
  }
  return (
    <div onClick={openLine} onMouseOver={showPointer}>
      <CodeBlock codeString={text} language="markdown" wraps theme={useThemeName()} />
    </div>
  )
}
