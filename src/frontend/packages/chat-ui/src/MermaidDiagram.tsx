// Draws a mermaid fence as a diagram in the host's `Frame`, and says how long a growing source rests before it is drawn.
"use client"

import { useEffect, useMemo, useState } from "react"
import { CodeBlock, type ColorScheme } from "./CodeBlock.tsx"
import type { DiagramFrame } from "./diagramFrame.ts"
import { fenceCode } from "./fenceCode.ts"
import { roleColor, type RoleColor } from "./themeColors.ts"

const SOURCE_REST_MS = 150

/** How long `code` rests before it is drawn: not at all for the code the component mounted with, a streamed fence grows every frame. */
export function useDrawDelayMs(code: string): number {
  const [mountedCode] = useState(code)
  return code === mountedCode ? 0 : SOURCE_REST_MS
}

/** Leaves out unresolved colors: mermaid then keeps its own default. */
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

// mermaid keeps global state that breaks when two diagrams are drawn at once
let mermaidQueue = Promise.resolve()

/** `code` as an SVG in the colors of `colorOf`; `id` must be fresh. Rejects when mermaid cannot draw it. */
export function enqueueMermaidRender(id: string, code: string, theme: ColorScheme, signal: AbortSignal, colorOf: RoleColor = roleColor): Promise<string> {
  const job = mermaidQueue.then(async () => {
    // Loaded on the first diagram: mermaid is large
    const [{ default: mermaid }, { math }] = await Promise.all([import("mermaid"), import("@mermaid-js/plugin-math")])
    signal.throwIfAborted()
    await mermaid.registerPlugins([math])
    // mermaid measures labels on a canvas, which ignores a font that is a CSS variable: pass the family it stands for
    const font = getComputedStyle(document.body).getPropertyValue("--font-sans").trim()

    mermaid.initialize({
      startOnLoad: false,
      // The only theme that takes all its colors from themeVariables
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

/** The size in px that mermaid laid the diagram out for. */
export function naturalSize(svg: string): { width: number; height: number } {
  const [, width, height] = /viewBox="\S+ \S+ (\S+) (\S+)"/.exec(svg) ?? []
  if (!Number(width) || !Number(height)) throw new Error("mermaid's drawing has no size")
  return { width: Number(width), height: Number(height) }
}

/** A mermaid fence as a diagram, its source as a code block while it grows or when it cannot be drawn. Needs `code.css`. */
export function MermaidDiagram({ code, theme, paletteKey, Frame }: { code: string; /** The page's: the colors come from `<html>`. */ theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame }) {
  // drawing null: the render failed
  const [result, setResult] = useState<{ code: string; drawing: { svg: string; width: number; height: number } | null } | null>(null)
  const drawDelayMs = useDrawDelayMs(code)

  useEffect(() => {
    const superseded = new AbortController()
    // mermaid fails on an id that the previous drawing still holds in the DOM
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
