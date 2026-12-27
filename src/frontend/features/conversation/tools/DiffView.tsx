// What an opened tool row shows as raw text: a file change, a file, a shell command, terminal output.
"use client"

import { useHighlightedLines } from "@gigachad/chat-ui/useHighlightedHtml"
import { memo, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react"
import type { PatchFile, PatchLine } from "@/lib/diff"
import { isRecord } from "@/lib/utils"
import { languageOfPath } from "./format"
import { isDiffOutput, meaningSpans, terminalLines, type TerminalLine } from "./terminalText"
import "./tools.css"

export function getResultDiff(details: unknown): string | null {
  if (!isRecord(details)) return null
  if (typeof details.patch === "string" && details.patch) return details.patch
  if (typeof details.diff === "string" && details.diff) return details.diff
  return null
}

const CLIPPED_LINES = 24
// Fewer hidden lines than this are shown: a button would take their place
const MIN_HIDDEN_LINES = 4
const MAX_HIGHLIGHTED_CHARS = 200_000

/** A long text cut to its `keep` end, the rest one click away; kept at the end it follows what is appended. */
function Clipped({ total, keep, children }: { total: number; keep: "start" | "end"; children: (start: number, end: number) => ReactNode }) {
  const [showAll, setShowAll] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)
  const isAtEnd = useRef(true)
  const hidden = showAll || total - CLIPPED_LINES < MIN_HIDDEN_LINES ? 0 : total - CLIPPED_LINES

  // No dependencies: the end moves with every appended line and with "Show earlier lines"
  useLayoutEffect(() => {
    const scroller = scrollRef.current
    if (scroller && keep === "end" && isAtEnd.current) scroller.scrollTop = scroller.scrollHeight
  })

  const button = hidden > 0 && (
    <button type="button" className="pi-tool-call-more" data-keep={keep} onClick={() => setShowAll(true)}>
      Show {hidden} {keep === "end" ? "earlier" : "more"} lines
    </button>
  )
  return (
    <>
      {keep === "end" && button}
      <div
        ref={scrollRef}
        className="pi-tool-call-scroll"
        onScroll={({ currentTarget: { scrollTop, scrollHeight, clientHeight } }) => { isAtEnd.current = scrollHeight - scrollTop - clientHeight < 8 }}
      >
        {keep === "end" ? children(hidden, total) : children(0, total - hidden)}
      </div>
      {keep === "start" && button}
    </>
  )
}

/** Null until highlighted, and for very long code. */
function useLineMarkup(code: string, language: string): string[] | null {
  const highlighted = useHighlightedLines(code, language, code.length <= MAX_HIGHLIGHTED_CHARS)
  return useMemo(() => {
    if (!highlighted) return null
    return highlighted.settled ? [...highlighted.settled.split("\n"), highlighted.tail] : [highlighted.tail]
  }, [highlighted])
}

const MARKERS: Partial<Record<PatchLine["kind"], string>> = { added: "+", removed: "−" }

function CodeLine({ kind = "context", number, text, markup }: { kind?: "context" | "added" | "removed"; number: number | null; text: string; markup?: string }) {
  return (
    <div className="pi-code-line" data-kind={kind}>
      <span className="pi-code-number">{number ?? ""}</span>
      <span className="pi-code-marker">{MARKERS[kind]}</span>
      {markup === undefined
        ? <span className="pi-code-text">{text}</span>
        // The markup is Shiki's own output, which escapes the code's text: no markup of the code reaches the DOM
        : <span className="pi-code-text" dangerouslySetInnerHTML={{ __html: markup }} />}
    </div>
  )
}

export function FileText({ text, path, firstLine = 1, keep }: { text: string; path: string | null; firstLine?: number; keep: "start" | "end" }) {
  const code = text.replace(/\n$/, "")
  const lines = useMemo(() => code.split("\n"), [code])
  const markup = useLineMarkup(code, languageOfPath(path))
  return (
    <div className="pi-code">
      <Clipped total={lines.length} keep={keep}>
        {(start, end) => lines.slice(start, end).map((line, index) => (
          <CodeLine key={start + index} number={firstLine + start + index} text={line} markup={markup?.[start + index]} />
        ))}
      </Clipped>
    </div>
  )
}

/** `path` names the file when the diff does not. */
export function DiffView({ files, path }: { files: readonly PatchFile[]; path: string | null }) {
  return (
    <div className="pi-code pi-tool-call-scroll">
      {files.map((file, index) => (
        <div key={index}>
          {files.length > 1 && <div className="pi-code-file">{file.newPath && file.newPath !== "/dev/null" ? file.newPath : file.oldPath}</div>}
          <FileDiff file={file} path={path ?? file.newPath ?? null} />
        </div>
      ))}
    </div>
  )
}

function FileDiff({ file, path }: { file: PatchFile; path: string | null }) {
  // Each side is highlighted on its own, a line then takes the markup of the side it belongs to
  const sides = useMemo(() => {
    const textOf = (omitted: PatchLine["kind"]) => file.lines.filter(({ kind }) => kind !== omitted && kind !== "hunk" && kind !== "note").map((line) => line.text).join("\n")
    return { old: textOf("added"), new: textOf("removed") }
  }, [file])
  const language = languageOfPath(path)
  const oldMarkup = useLineMarkup(sides.old, language)
  const newMarkup = useLineMarkup(sides.new, language)
  let oldIndex = 0
  let newIndex = 0
  return file.lines.map((line, index) => {
    if (line.kind === "note") return null
    if (line.kind === "hunk") return index === 0 ? null : <div key={index} className="pi-code-gap" aria-hidden>⋯</div>
    const markup = line.kind === "removed" ? oldMarkup?.[oldIndex] : newMarkup?.[newIndex]
    if (line.kind !== "added") oldIndex++
    if (line.kind !== "removed") newIndex++
    return <CodeLine key={index} kind={line.kind} number={line.newNumber ?? line.oldNumber} text={line.text} markup={markup} />
  })
}

export function ShellCommand({ command }: { command: string }) {
  const markup = useLineMarkup(command, "bash")
  return (
    <div className="pi-shell-command pi-tool-call-scroll">
      <span className="pi-shell-prompt" aria-hidden>$</span>
      {markup ? <code dangerouslySetInnerHTML={{ __html: markup.join("\n") }} /> : <code>{command}</code>}
    </div>
  )
}

const TerminalLineView = memo(function TerminalLineView({ line, isDiff }: { line: TerminalLine; isDiff: boolean }) {
  const spans = typeof line === "string" ? meaningSpans(line, isDiff) : line
  return <>{spans.map(({ text, tone, color, bold, dim, italic, underline }, index) => (
    tone || color || bold || dim || italic || underline ? (
      <span
        key={index} data-tone={tone} data-dim={dim} data-bold={bold} data-italic={italic} data-underline={underline}
        // Mixed with the text colour, so a colour picked for a dark terminal stays readable on light paper
        style={color ? { color: `color-mix(in oklab, ${color} 75%, var(--ink))` } : undefined}
      >{text}</span>
    ) : text
  ))}</>
})

function TerminalText({ text, start = 0, end }: { text: string; start?: number; end?: number }) {
  const lines = useMemo(() => terminalLines(text), [text])
  const isDiff = useMemo(() => isDiffOutput(text), [text])
  return <>{lines.slice(start, end).map((line, index) => (
    <span key={start + index}>{index > 0 && "\n"}<TerminalLineView line={line} isDiff={isDiff} /></span>
  ))}</>
}

/** A tool's text output; `isError`: all of it is the error message. */
export function PairedResult({ text, isEmpty, isError, keep = "end" }: { text: string; isEmpty: boolean; isError: boolean; keep?: "start" | "end" }) {
  const shown = text.trimEnd()
  if (isEmpty) return <pre className="pi-tool-call-output" data-empty="true">(no output)</pre>
  return (
    <Clipped total={shown.split("\n").length} keep={keep}>
      {(start, end) => (
        <pre className="pi-tool-call-output" data-error={isError || undefined}>
          {isError ? shown.split("\n").slice(start, end).join("\n") : <TerminalText text={shown} start={start} end={end} />}
        </pre>
      )}
    </Clipped>
  )
}
