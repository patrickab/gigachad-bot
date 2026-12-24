/**
 * Draws a mermaid fence as a diagram, and paces how both diagram kinds (`MarkmapDiagram.tsx` too) follow a growing source.
 *
 * - The source a diagram mounts with is drawn at once, a changed one only after it rested: a streamed fence grows every frame
 * - mermaid is a singleton: renders run one at a time, each with a fresh id, and a superseded one is skipped before it begins
 * - `CodeBlock.tsx` shows the source while it grows and when mermaid rejects it
 */
"use client"

import { useEffect, useState } from "react"
import { CodeBlock, type ColorScheme } from "./CodeBlock.tsx"
import { DIAGRAM_DARK, DIAGRAM_LIGHT } from "./diagramPalette.ts"
import { fenceCode } from "./selectionToMarkdown.ts"

const SOURCE_REST_MS = 150

/** How long `code` must rest before it is drawn: not at all for the code the component mounted with. */
export function useDrawDelayMs(code: string): number {
  const [mountedCode] = useState(code)
  return code === mountedCode ? 0 : SOURCE_REST_MS
}

// ponytail: mutex serializes mermaid renders, it's a singleton that corrupts on concurrent calls
let mermaidQueue = Promise.resolve()

function enqueueMermaidRender(id: string, code: string, theme: ColorScheme, signal: AbortSignal): Promise<string> {
  const job = mermaidQueue.then(async () => {
    // Loaded on the first diagram: mermaid is large and most messages have none.
    const [{ default: mermaid }, { math }] = await Promise.all([import("mermaid"), import("@mermaid-js/plugin-math")])
    signal.throwIfAborted()
    await mermaid.registerPlugins([math])
    // mermaid measures labels on a canvas, which ignores a font that is a CSS variable: pass the family it stands for
    const font = getComputedStyle(document.body).getPropertyValue("--font-sans").trim()
    const c = theme === "light" ? DIAGRAM_LIGHT : DIAGRAM_DARK

    // theme: "base" is the only mermaid theme fully driven by themeVariables; named
    // themes recompute their own palette and ignore overrides. Re-initialize every
    // render (cheap, inside the mutex) so theme switches never inherit stale config.
    mermaid.initialize({
      startOnLoad: false,
      theme: "base",
      securityLevel: "strict",
      fontFamily: font ? `${font}, system-ui, sans-serif` : "system-ui, sans-serif",
      logLevel: "fatal",
      themeVariables: {
        primaryColor: c.surfaceElevated,
        primaryTextColor: c.ink,
        primaryBorderColor: c.inkFaint,
        secondaryColor: c.surface,
        secondaryTextColor: c.inkMuted,
        secondaryBorderColor: c.inkFaint,
        tertiaryColor: c.paper,
        tertiaryTextColor: c.inkSubtle,
        tertiaryBorderColor: c.inkFaint,
        lineColor: c.inkFaint,
        textColor: c.ink,
        mainBkg: c.surfaceElevated,
        nodeBorder: c.inkFaint,
        clusterBkg: c.surface,
        clusterBorder: c.inkFaint,
        edgeLabelBackground: c.paper,
        fontSize: "14px",
      },
    })
    await mermaid.parse(code)
    const { svg } = await mermaid.render(id, code)
    return svg
  })
  mermaidQueue = job.then(() => undefined, () => undefined)
  return job
}

/** A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails. Styled by `code.css`. */
export function MermaidDiagram({ code, theme }: { code: string; theme: ColorScheme }) {
  // svg null: the render failed
  const [result, setResult] = useState<{ code: string; svg: string | null } | null>(null)
  const drawDelayMs = useDrawDelayMs(code)

  useEffect(() => {
    const superseded = new AbortController()
    // Fresh id per render. Reusing one collides with the previous SVG still in the DOM
    // (re-render on theme switch), which makes mermaid.render fail.
    const id = `mmd-${Math.random().toString(36).slice(2)}`
    const draw = () => {
      enqueueMermaidRender(id, code, theme, superseded.signal)
        .then((svg) => { if (!superseded.signal.aborted) setResult({ code, svg }) })
        .catch(() => { if (!superseded.signal.aborted) setResult({ code, svg: null }) })
    }
    const timer = setTimeout(draw, drawDelayMs)
    return () => {
      clearTimeout(timer)
      superseded.abort()
    }
  }, [code, theme, drawDelayMs])

  // A result for earlier code is stale. One in the other theme stays until it is redrawn.
  const current = result?.code === code ? result : null
  const isGrowing = !current && drawDelayMs > 0
  if (isGrowing || current?.svg === null) return <CodeBlock codeString={code} language="mermaid" theme={theme} />
  if (!current) return <div className="gc-diagram-pending">Rendering diagram…</div>

  return (
    <div
      data-markdown-source={fenceCode("mermaid", code)}
      className="gc-diagram"
      dangerouslySetInnerHTML={{ __html: current.svg }}
    />
  )
}
