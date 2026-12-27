/**
 * Draws a mermaid fence as a diagram in the host's `Frame`, which pans and zooms it, and paces how both diagram kinds (`MarkmapDiagram.tsx` too) follow a growing source.
 *
 * - The source a diagram mounts with is drawn at once, a changed one only after it rested: a streamed fence grows every frame
 * - mermaid is a singleton: renders run one at a time, each with a fresh id, and a superseded one is skipped before it begins
 * - Its colors are the role colors on `<html>` when it renders (`themeColors.ts`): the `theme` prop must be the page's, and
 *   a change of it draws again
 * - `CodeBlock.tsx` shows the source while it grows and when mermaid rejects it
 */
"use client"

import { useEffect, useMemo, useState } from "react"
import { CodeBlock, type ColorScheme } from "./CodeBlock.tsx"
import type { DiagramFrame } from "./diagramFrame.ts"
import { fenceCode } from "./fenceCode.ts"
import { roleColor, type RoleColor } from "./themeColors.ts"

const SOURCE_REST_MS = 150

/** How long `code` must rest before it is drawn: not at all for the code the component mounted with. */
export function useDrawDelayMs(code: string): number {
  const [mountedCode] = useState(code)
  return code === mountedCode ? 0 : SOURCE_REST_MS
}

/** mermaid's color variables from `roleColor`, without the unresolved ones: mermaid then keeps its own default. */
function mermaidColors(roleColor: RoleColor): Record<string, string> {
  const ink = roleColor("--ink")
  const inkMuted = roleColor("--ink-muted")
  const inkSubtle = roleColor("--ink-subtle")
  const inkFaint = roleColor("--ink-faint")
  const paper = roleColor("--paper")
  const surface = roleColor("--surface")
  const surfaceElevated = roleColor("--surface-elevated")
  const colors = {
    primaryColor: surfaceElevated,
    primaryTextColor: ink,
    primaryBorderColor: inkFaint,
    secondaryColor: surface,
    secondaryTextColor: inkMuted,
    secondaryBorderColor: inkFaint,
    tertiaryColor: paper,
    tertiaryTextColor: inkSubtle,
    tertiaryBorderColor: inkFaint,
    lineColor: inkFaint,
    textColor: ink,
    mainBkg: surfaceElevated,
    nodeBorder: inkFaint,
    clusterBkg: surface,
    clusterBorder: inkFaint,
    edgeLabelBackground: paper,
    noteBkgColor: surface,
    noteTextColor: ink,
    noteBorderColor: inkFaint,
  }
  return Object.fromEntries(Object.entries(colors).filter((entry): entry is [string, string] => entry[1] !== undefined))
}

// ponytail: mutex serializes mermaid renders, it's a singleton that corrupts on concurrent calls
let mermaidQueue = Promise.resolve()

/** `code` as an SVG in the colors of `colorOf`; `id` must be fresh. Rejects when mermaid cannot draw it. */
export function enqueueMermaidRender(id: string, code: string, theme: ColorScheme, signal: AbortSignal, colorOf: RoleColor = roleColor): Promise<string> {
  const job = mermaidQueue.then(async () => {
    // Loaded on the first diagram: mermaid is large and most messages have none.
    const [{ default: mermaid }, { math }] = await Promise.all([import("mermaid"), import("@mermaid-js/plugin-math")])
    signal.throwIfAborted()
    await mermaid.registerPlugins([math])
    // mermaid measures labels on a canvas, which ignores a font that is a CSS variable: pass the family it stands for
    const font = getComputedStyle(document.body).getPropertyValue("--font-sans").trim()

    // theme: "base" is the only mermaid theme fully driven by themeVariables; named
    // themes recompute their own palette and ignore overrides. Re-initialize every
    // render (cheap, inside the mutex) so theme switches never inherit stale config.
    mermaid.initialize({
      startOnLoad: false,
      theme: "base",
      securityLevel: "strict",
      fontFamily: font ? `${font}, system-ui, sans-serif` : "system-ui, sans-serif",
      logLevel: "fatal",
      // darkMode steers the colors mermaid derives itself
      themeVariables: { darkMode: theme === "dark", ...mermaidColors(colorOf), fontSize: "14px" },
    })
    await mermaid.parse(code)
    const { svg } = await mermaid.render(id, code)
    return svg
  })
  mermaidQueue = job.then(() => undefined, () => undefined)
  return job
}

/** The size mermaid laid the diagram out for, from the drawing's `viewBox`. */
export function naturalSize(svg: string): { width: number; height: number } {
  const [, width, height] = /viewBox="\S+ \S+ (\S+) (\S+)"/.exec(svg) ?? []
  if (!Number(width) || !Number(height)) throw new Error("mermaid's drawing has no size")
  return { width: Number(width), height: Number(height) }
}

/** A mermaid fence rendered to SVG in the host's color scheme, the source as a code block while it grows or when it fails. Styled by `code.css`. */
export function MermaidDiagram({ code, theme, paletteKey, Frame }: { code: string; theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame }) {
  // drawing null: the render failed
  const [result, setResult] = useState<{ code: string; drawing: { svg: string; width: number; height: number } | null } | null>(null)
  const drawDelayMs = useDrawDelayMs(code)

  useEffect(() => {
    const superseded = new AbortController()
    // Fresh id per render. Reusing one collides with the previous SVG still in the DOM
    // (re-render on theme switch), which makes mermaid.render fail.
    const id = `mmd-${Math.random().toString(36).slice(2)}`
    const draw = () => {
      enqueueMermaidRender(id, code, theme, superseded.signal)
        .then((svg) => { if (!superseded.signal.aborted) setResult({ code, drawing: { svg, ...naturalSize(svg) } }) })
        .catch(() => { if (!superseded.signal.aborted) setResult({ code, drawing: null }) })
    }
    const timer = setTimeout(draw, drawDelayMs)
    return () => {
      clearTimeout(timer)
      superseded.abort()
    }
  }, [code, theme, paletteKey, drawDelayMs])

  // A result for earlier code is stale. One in the other theme stays until it is redrawn.
  const current = result?.code === code ? result : null
  const drawing = current?.drawing
  const bounds = useMemo(() => drawing ? { x: 0, y: 0, width: drawing.width, height: drawing.height } : null, [drawing])
  const source = useMemo(() => fenceCode("mermaid", code), [code])
  const isGrowing = !current && drawDelayMs > 0
  if (isGrowing || drawing === null) return <CodeBlock codeString={code} language="mermaid" theme={theme} />
  if (!drawing) return <div className="gc-diagram-pending">Rendering diagram…</div>

  return (
    <Frame source={source} bounds={bounds}>
      <div className="gc-mermaid" style={{ width: drawing.width, height: drawing.height }} dangerouslySetInnerHTML={{ __html: drawing.svg }} />
    </Frame>
  )
}
