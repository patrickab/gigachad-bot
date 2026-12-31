// The code block of conversations and documents: highlighted, numbered lines under a header with a copy button.
"use client"

import { Fragment, type CSSProperties } from "react"
import { CopyFailedAlert } from "./CopyFailedAlert.tsx"
import { copyText } from "./copyText.ts"
import { COPY_ICONS, useActionFeedback } from "./useActionFeedback.ts"
import { useHighlightedLines } from "./useHighlightedHtml.ts"

export type ColorScheme = "light" | "dark"

export interface CodeBlockProps {
  codeString: string
  language: string
  /** Neither highlighting nor line numbers, for diagrams drawn with text characters. */
  plain?: boolean
  /** Long lines continue below instead of scrolling sideways, for prose. */
  wraps?: boolean
}

export interface ThemedCodeBlockProps extends CodeBlockProps {
  theme: ColorScheme
}

/** Highlighted code with numbered lines under a header with its language and a copy button. Needs `code.css`. */
export function CodeBlock({ codeString, language, plain = false, wraps = false, theme }: ThemedCodeBlockProps) {
  const { outcome, run } = useActionFeedback()
  const CopyIcon = COPY_ICONS[outcome]
  const highlighted = useHighlightedLines(codeString, language, !plain)
  const lines = codeString.split("\n")
  const className = ["gc-code", plain && "gc-code-plain", wraps && "gc-code-wrapped"].filter(Boolean).join(" ")
  const gutter = { "--gc-code-gutter": `${String(lines.length).length}ch` } as CSSProperties

  return (
    <div className={className} data-theme={theme} data-code-language={language === "text" ? "" : language} style={gutter}>
      <div className="gc-code-header">
        <span className="gc-code-language">{plain ? "" : language}</span>
        <button type="button" aria-label={plain ? "Copy diagram" : "Copy code"} onClick={() => run(() => copyText(codeString))} className="gc-code-copy" data-outcome={outcome}>
          <CopyIcon size={14} aria-hidden="true" />
        </button>
        {outcome === "failed" && <CopyFailedAlert />}
      </div>
      {highlighted ? (
        // Two nodes, so that a streamed character replaces only the last line. Shiki escapes the code in its markup
        <pre className={highlighted.preClass} style={highlighted.preStyle as CSSProperties} tabIndex={0}>
          <code>
            {highlighted.settled && <><span dangerouslySetInnerHTML={{ __html: highlighted.settled }} />{"\n"}</>}
            <span dangerouslySetInnerHTML={{ __html: highlighted.tail }} />
          </code>
        </pre>
      ) : (
        // Shiki's `.line` spans, so nothing shifts when highlighting arrives
        <pre className="gc-code-fallback"><code>{lines.map((line, index) => (
          <Fragment key={index}>{index > 0 && "\n"}<span className="line">{line}</span></Fragment>
        ))}</code></pre>
      )}
    </div>
  )
}
