type PlotLayout = Record<string, unknown>

/** App colors a plot is themed with, read from the CSS variables. */
export interface PlotTheme {
  isLight: boolean
  /** Text and strong marks: the app's muted ink, since full ink glares on a dark card. */
  ink: string
  /** Outlines of sliders and buttons. */
  inkFaint: string
  surfaceElevated: string
  grid: string
  /** Lightness range, 0 to 1, in which trace colors stand out from a custom theme's surfaces. */
  traceLimits: readonly [min: number, max: number]
  sansFont: string
}

// A small categorical palette, not the app's monochrome ink scale: distinguishing 4-6 traces
// needs separable hues, but stays muted (low chroma) rather than the saturated rainbow Plotly
// defaults to, so it still reads as "this app" and not "a generic chart library".
const COLORWAY_HUES = [250, 25, 150, 320, 200, 60]

function colorwayOf({ isLight, traceLimits: [min, max] }: PlotTheme) {
  const lightness = Math.min(max, Math.max(min, isLight ? 0.52 : 0.72))
  return COLORWAY_HUES.map((hue) => `oklch(${+(lightness * 100).toFixed(1)}% ${isLight ? 0.13 : 0.11} ${hue})`)
}

const MODEL_SIZING_KEYS = new Set(["autosize", "height", "width"])

/** A model layout entry spread as the model wrote it. */
const entry = (value: unknown) => value as PlotLayout | undefined

// Row count from `layout.grid.rows`, else the number of distinct vertical domains of y axes and 3D scenes, so stacked subplots get proportional height.
export function subplotRowsFor(layout: PlotLayout | undefined) {
  const gridRows = entry(layout?.grid)?.rows
  if (typeof gridRows === "number" && Number.isInteger(gridRows) && gridRows > 0) return gridRows

  const domains = Object.entries(layout ?? {})
    .filter(([key, value]) => /^(?:yaxis|scene)\d*$/.test(key) && value && typeof value === "object")
    .map(([key, part]) => key.startsWith("scene") ? entry((part as PlotLayout).domain)?.y : (part as PlotLayout).domain)
    .filter((domain): domain is [number, number] => Array.isArray(domain)
      && domain.length === 2
      && domain.every((value) => typeof value === "number"))
    .map(([start, end]) => `${start}:${end}`)
  return Math.max(1, new Set(domains).size)
}

// Per-row height: 0.6 aspect ratio clamped to 300-560px
export function chartHeightFor(width: number, rows: number) {
  return Math.min(560, Math.max(300, Math.round(width * 0.6))) * rows
}

/** The model's layout without its sizing: sizing comes from the measured host, never from the model. */
export function withoutModelSizing(layout: PlotLayout | undefined): PlotLayout {
  return Object.fromEntries(Object.entries(layout ?? {}).filter(([key]) => !MODEL_SIZING_KEYS.has(key)))
}

// Neutral colors a script hardcodes (or Plotly's own template brings) and that fit only one theme
const NAMED_NEUTRALS: Record<string, string> = {
  white: "#ffffff", black: "#000000", whitesmoke: "#f5f5f5", gainsboro: "#dcdcdc", lightgray: "#d3d3d3", lightgrey: "#d3d3d3",
  silver: "#c0c0c0", darkgray: "#a9a9a9", darkgrey: "#a9a9a9", gray: "#808080", grey: "#808080", dimgray: "#696969", dimgrey: "#696969",
}
/** Text and arrow color of Plotly's default template: a dark blue made for white paper. */
const TEMPLATE_INK = "#2a3f5f"
const NEUTRAL_SPREAD = 24
const NEAR_BLACK = 64
const NEAR_WHITE = 200
/** Greys on the ground's side of this vanish on it, so they count as black or white too. */
const MIDDLE_GREY = 128

/** Red, green, blue (0-255) and alpha of a hex, rgb() or neutral named color; null for any other. */
function channels(color: string): [number, number, number, number] | null {
  const name = color.trim().toLowerCase()
  const text = NAMED_NEUTRALS[name] ?? name
  const hex = /^#([\da-f]{3,4}|[\da-f]{6}|[\da-f]{8})$/.exec(text)?.[1]
  if (hex) {
    const full = hex.length < 6 ? [...hex].map((digit) => digit + digit).join("") : hex
    const [r, g, b, a = 255] = (full.match(/../g) ?? []).map((pair) => parseInt(pair, 16))
    return [r, g, b, a / 255]
  }
  const parts = /^rgba?\(([^)]+)\)$/.exec(text)?.[1].split(/[\s,/]+/).filter(Boolean).map(Number)
  if (!parts || parts.length < 3 || parts.some(Number.isNaN)) return null
  return [parts[0], parts[1], parts[2], parts[3] ?? 1]
}

function withAlpha(color: string, alpha: number) {
  const rgb = channels(color)
  return rgb && alpha < 1 ? `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})` : color
}

type ColorRole = "text" | "ground" | "mark"

/** Black and white become the theme's ink, or its card color where they fill a ground; other colors stay. */
function remapped(color: string, role: ColorRole, theme: PlotTheme) {
  const rgb = channels(color)
  if (!rgb || rgb[3] === 0) return color
  const [r, g, b, alpha] = rgb
  const [low, high] = [Math.min(r, g, b), Math.max(r, g, b)]
  if (color.toLowerCase() !== TEMPLATE_INK) {
    if (high - low > NEUTRAL_SPREAD) return color
    const isVanishing = theme.isLight ? low > MIDDLE_GREY : high < MIDDLE_GREY
    if (role !== "text" && high > NEAR_BLACK && low < NEAR_WHITE && !isVanishing) return color
  }
  // Faint neutral text on a card is unreadable, so text always takes the whole ink
  if (role === "text") return theme.ink
  return withAlpha(role === "ground" ? theme.surfaceElevated : theme.ink, alpha)
}

function roleOf(key: string, path: readonly string[]): ColorRole {
  const parent = path.at(-1) ?? ""
  if (/font$/i.test(parent)) return "text"
  // An outline around a marker separates it from the ground
  return key.endsWith("bgcolor") || (parent === "line" && path.at(-2) === "marker") ? "ground" : "mark"
}

/**
 * A part of a figure (traces, layout, frames) with its hardcoded blacks and whites in the app's colors.
 * Color scales stay as written: their colors encode data.
 */
export function withAppNeutrals<T>(part: T, theme: PlotTheme, path: readonly string[] = []): T {
  if (Array.isArray(part)) {
    // Data arrays hold plain values and can be huge: only lists of objects are entered
    return (part.some((item) => item && typeof item === "object" && !Array.isArray(item))
      ? part.map((item) => withAppNeutrals(item, theme, path))
      : part) as T
  }
  if (!part || typeof part !== "object" || ArrayBuffer.isView(part)) return part
  return Object.fromEntries(Object.entries(part).map(([key, value]) => {
    if (key.includes("colorscale") || key === "colorway") return [key, value]
    if (!key.endsWith("color")) return [key, withAppNeutrals(value, theme, [...path, key])]
    const role = roleOf(key, path)
    const mapped = (item: unknown) => (typeof item === "string" ? remapped(item, role, theme) : item)
    return [key, Array.isArray(value) ? value.map(mapped) : mapped(value)]
  })) as T
}

/** A CSS color as rgb(), the one notation Plotly's own color code and its WebGL scenes both read. */
function asRgb(color: string) {
  const context = document.createElement("canvas").getContext("2d", { willReadFrequently: true })
  if (!context || !color) return color
  context.fillStyle = color
  context.fillRect(0, 0, 1, 1)
  const [r, g, b] = context.getImageData(0, 0, 1, 1).data
  return `rgb(${r}, ${g}, ${b})`
}

/** The app theme from the document's CSS variables. */
export function readPlotTheme(isLight: boolean): PlotTheme {
  const style = getComputedStyle(document.documentElement)
  return {
    isLight,
    ink: asRgb(style.getPropertyValue("--ink-muted").trim()),
    inkFaint: asRgb(style.getPropertyValue("--ink-faint").trim()),
    surfaceElevated: asRgb(style.getPropertyValue("--surface-elevated").trim()),
    grid: style.getPropertyValue("--chart-grid").trim(),
    traceLimits: [Number(style.getPropertyValue("--code-min-quiet")), Number(style.getPropertyValue("--code-max-quiet")) || 1],
    sansFont: style.getPropertyValue("--font-sans").trim() || "system-ui, sans-serif",
  }
}

/** The entries of a layout list (sliders, menus), each with the themed colors on top. */
function themedControls(controls: unknown, colors: PlotLayout, ink: string) {
  if (!Array.isArray(controls)) return controls
  return controls.map((control: PlotLayout) => ({ ...control, ...colors, font: { ...entry(control.font), color: ink } }))
}

/** Model layout over themed defaults. Sizing, transparent backgrounds, axis and control colors are always themed. */
export function themedPlotLayout(writtenLayout: PlotLayout, theme: PlotTheme, size: { width: number; height: number } | null): PlotLayout {
  const { ink, inkFaint, surfaceElevated, grid, sansFont } = theme
  const modelLayout = withAppNeutrals(writtenLayout, theme)
  const axisDefaults = { gridcolor: grid, zerolinecolor: grid, linecolor: grid }
  // WebGL composites translucent walls on a transparent scene as near-white, so 3D walls stay off
  const sceneAxisDefaults = { ...axisDefaults, showbackground: false }
  const themedAxes = Object.fromEntries(
    Object.entries(modelLayout)
      .filter(([key, value]) => /^(?:x|y)axis\d*$/.test(key) && value && typeof value === "object")
      .map(([key, value]) => [key, { ...entry(value), ...axisDefaults }]),
  )
  const modelScene = entry(modelLayout.scene)
  return {
    margin: { t: 32, r: 16, b: 40, l: 48 },
    colorway: colorwayOf(theme),
    ...modelLayout,
    ...themedAxes,
    autosize: false,
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { ...entry(modelLayout.font), color: ink, family: sansFont, size: 12 },
    xaxis: { ...entry(modelLayout.xaxis), ...axisDefaults },
    yaxis: { ...entry(modelLayout.yaxis), ...axisDefaults },
    sliders: themedControls(modelLayout.sliders, { bgcolor: grid, activebgcolor: inkFaint, bordercolor: inkFaint, tickcolor: inkFaint }, ink),
    updatemenus: themedControls(modelLayout.updatemenus, { bgcolor: surfaceElevated, bordercolor: inkFaint }, ink),
    legend: { bgcolor: "transparent", ...entry(modelLayout.legend) },
    scene: {
      ...modelScene,
      aspectmode: modelScene?.aspectmode ?? "cube",
      bgcolor: "transparent",
      xaxis: { ...entry(modelScene?.xaxis), ...sceneAxisDefaults },
      yaxis: { ...entry(modelScene?.yaxis), ...sceneAxisDefaults },
      zaxis: { ...entry(modelScene?.zaxis), ...sceneAxisDefaults },
    },
    hoverlabel: {
      bgcolor: surfaceElevated,
      bordercolor: grid,
      font: { color: ink, family: sansFont },
      ...entry(modelLayout.hoverlabel),
    },
    hovermode: false,
    width: size?.width,
    height: size?.height,
  }
}
