// The code block of conversations and documents: highlighted, numbered lines under a header with a copy button.
"use client"

import { Fragment, type CSSProperties } from "react"
import { CopyFailedAlert } from "./CopyFailedAlert.tsx"
import { copyText } from "./copyText.ts"
import { COPY_ICONS, useActionFeedback } from "./useActionFeedback.ts"
import { useHighlightedLines } from "./useHighlightedHtml.ts"

/** Color scheme of the code and diagram renderers. The host passes its own, the package reads no theme state. */
export type ColorScheme = "light" | "dark"

/** A code fence. `plain` skips highlighting, for diagrams drawn with text characters. */
export interface CodeBlockProps {
  codeString: string
  language: string
  plain?: boolean
}

/** Props of the package's fenced-code renderers: the fence plus the host's color scheme. */
export interface ThemedCodeBlockProps extends CodeBlockProps {
  theme: ColorScheme
}

/** Syntax-highlighted code under a header with its language and a copy button, lines numbered. Shared by
 *  markdown-rendered fenced code and any other surface that needs to show a script (e.g. a tool call's source).
 *  `plain` skips highlighting and line numbers, for diagrams drawn with text characters. Styled by `code.css`. */
export function CodeBlock({ codeString, language, plain = false, theme }: ThemedCodeBlockProps) {
  const { outcome, run } = useActionFeedback()
  const CopyIcon = COPY_ICONS[outcome]
  // Highlighting is async, so the plain `<pre>` shows until it resolves.
  const highlighted = useHighlightedLines(codeString, language, !plain)
  const lines = codeString.split("\n")
  const gutter = { "--gc-code-gutter": `${String(lines.length).length}ch` } as CSSProperties

  return (
    <div className={plain ? "gc-code gc-code-plain" : "gc-code"} data-theme={theme} data-code-language={language === "text" ? "" : language} style={gutter}>
      <div className="gc-code-header">
        <span className="gc-code-language">{plain ? "" : language}</span>
        <button type="button" aria-label={plain ? "Copy diagram" : "Copy code"} onClick={() => run(() => copyText(codeString))} className="gc-code-copy" data-outcome={outcome}>
          <CopyIcon size={14} aria-hidden="true" />
        </button>
        {outcome === "failed" && <CopyFailedAlert />}
      </div>
      {highlighted ? (
        // Settled lines and the last line are separate nodes: a streamed character replaces the last line's markup only.
        // The markup is Shiki's own output (`hastToHtml`), which escapes the code's text: no markup of the code reaches the DOM
        <div className="gc-code-highlighted">
          <pre className={highlighted.preClass} style={highlighted.preStyle as CSSProperties} tabIndex={0}>
            <code>
              {highlighted.settled && <><span dangerouslySetInnerHTML={{ __html: highlighted.settled }} />{"\n"}</>}
              <span dangerouslySetInnerHTML={{ __html: highlighted.tail }} />
            </code>
          </pre>
        </div>
      ) : (
        // Same `.line` spans as Shiki's output, so line numbers show before highlighting and nothing shifts.
        <pre className="gc-code-fallback"><code>{lines.map((line, index) => (
          <Fragment key={index}>{index > 0 && "\n"}<span className="line">{line}</span></Fragment>
        ))}</code></pre>
      )}
    </div>
  )
}
