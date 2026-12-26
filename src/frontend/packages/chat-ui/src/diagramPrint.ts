/**
 * Draws a mermaid or markmap fence once more for paper: as SVG text in the light theme's colors on white, whatever theme is active.
 *
 * - The backend prints it as PDF (`lib/assistant/plot_image.py`), in a page that has the app's font and KaTeX's stylesheet but runs no script
 * - The picture is drawn at natural size, a mind map with every branch open
 */
import { loadMarkmap, mapBounds, MARKMAP_COLOR_ROLES } from "./MarkmapDiagram.tsx"
import { enqueueMermaidRender, naturalSize } from "./MermaidDiagram.tsx"
import { paperColor } from "./themeColors.ts"

export interface PrintedDiagram {
  svg: string
  /** Natural size in CSS px. */
  width: number
  height: number
}

/** The drawing of `fence`, a whole Markdown fence. Rejects when it is no diagram or cannot be drawn. */
export async function drawDiagramForPrint(fence: string): Promise<PrintedDiagram> {
  const [, language, code] = /^`{3,}(mermaid|markmap)[^\n]*\n([\s\S]*?)\n?`{3,}\s*$/.exec(fence) ?? []
  if (!language) throw new Error("This file holds no diagram")
  return language === "mermaid" ? drawMermaid(code) : drawMarkmap(code)
}

async function drawMermaid(code: string): Promise<PrintedDiagram> {
  const id = `mmd-print-${Math.random().toString(36).slice(2)}`
  const svg = await enqueueMermaidRender(id, code, "light", new AbortController().signal, paperColor)
  return { svg, ...naturalSize(svg) }
}

async function drawMarkmap(code: string): Promise<PrintedDiagram> {
  const { Transformer, Markmap } = await loadMarkmap()
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg")
  svg.classList.add("gc-markmap")
  // markmap measures its texts, so it needs a place on the page
  svg.style.cssText = "position: fixed; left: -99999px; top: 0"
  const font = getComputedStyle(document.body).getPropertyValue("--font-sans").trim()
  svg.style.setProperty("--markmap-font", `400 15px/20px ${font ? `${font}, ` : ""}system-ui, sans-serif`)
  for (const [variable, role] of Object.entries(MARKMAP_COLOR_ROLES)) svg.style.setProperty(variable, paperColor(role) ?? "")
  document.body.append(svg)
  const lineColor = paperColor("--ink-faint") ?? "currentColor"
  const map = new Markmap(svg, { autoFit: false, duration: 0, paddingX: 16, initialExpandLevel: -1, zoom: false, pan: false })
  try {
    await map.setData(new Transformer().transform(code).root, { color: () => lineColor })
    // Transitions of no length still end a frame later
    await new Promise((resolve) => setTimeout(resolve, 100))
    const { x, y, width, height } = mapBounds(map)
    const picture = svg.cloneNode(true) as SVGSVGElement
    picture.style.removeProperty("position")
    picture.setAttribute("viewBox", `${x} ${y} ${width} ${height}`)
    return { svg: picture.outerHTML, width, height }
  } finally {
    map.destroy()
    svg.remove()
  }
}
