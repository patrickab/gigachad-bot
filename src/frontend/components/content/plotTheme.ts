type PlotLayout = Record<string, unknown>

/** App colors a plot is themed with, read from the CSS variables. */
export interface PlotTheme {
  isLight: boolean
  /** Text and strong marks: the app's muted ink, since full ink glares on a dark card. */
  ink: string
  /** What black becomes in a figure: the full ink, so that dark text stays readable on colored grounds. */
  strongInk: string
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

/** Text and arrow color of Plotly's default template, which no script chose. */
const TEMPLATE_INK = "#2a3f5f"
const CONTRAST_ON_PAPER = 21 // black on white, the largest there is

type Channels = readonly [red: number, green: number, blue: number, alpha: number]

/** Red, green, blue (0-255) and alpha of a hex or rgb() color; null for any other. */
function channels(color: string): Channels | null {
  const text = color.trim().toLowerCase()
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

const otherColors = new Map<string, Channels | null>([["white", [255, 255, 255, 1]], ["black", [0, 0, 0, 1]], ["transparent", null]])

/** The channels of a color in any other notation, e.g. `crimson` or `hsl(…)`; null when the browser knows none. */
function otherChannels(color: string) {
  const name = color.trim().toLowerCase()
  if (!otherColors.has(name)) {
    const isColor = typeof CSS !== "undefined" && "supports" in CSS && CSS.supports("color", name)
    const [r, g, b, a] = (isColor && pixelOf(name)) || []
    otherColors.set(name, a === undefined ? null : [r, g, b, a / 255])
  }
  return otherColors.get(name) ?? null
}

const toLinear = (channel: number) => (channel <= 0.04045 ? channel / 12.92 : ((channel + 0.055) / 1.055) ** 2.4)
const fromLinear = (channel: number) => (channel <= 0.0031308 ? channel * 12.92 : 1.055 * channel ** (1 / 2.4) - 0.055)

/** Luminance as WCAG counts contrast with it: the contrast of two colors is the ratio of these. */
function luminanceOf([red, green, blue]: readonly number[]) {
  const [r, g, b] = [red, green, blue].map((channel) => toLinear(channel / 255))
  return 0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05
}

function oklabOf([red, green, blue]: readonly number[]) {
  const [r, g, b] = [red, green, blue].map((channel) => toLinear(channel / 255))
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ]
}

/** Red, green and blue, 0 to 255; outside of that where no screen shows the color. */
function rgbOfOklab(lightness: number, a: number, b: number) {
  const l = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const m = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const s = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ].map((channel) => 255 * fromLinear(Math.max(0, channel)))
}

const isShowable = (rgb: readonly number[]) => rgb.every((channel) => channel <= 255.5)
const clipped = (rgb: readonly number[]) => rgb.map((channel) => Math.round(Math.min(255, Math.max(0, channel))))

/** The color with the hue of `rgb` and the given luminance, paler where no screen shows it as colorful. */
function withLuminance(rgb: readonly number[], luminance: number) {
  const [, a, b] = oklabOf(rgb)
  let shown: number[] = []
  for (const share of [1, 0.8, 0.6, 0.4, 0.2, 0]) {
    let [low, high] = [0, 1]
    for (let step = 0; step < 20; step++) {
      const middle = (low + high) / 2
      if (luminanceOf(clipped(rgbOfOklab(middle, a * share, b * share))) < luminance) low = middle
      else high = middle
    }
    const color = rgbOfOklab(high, a * share, b * share)
    shown = clipped(color)
    if (isShowable(color)) break
  }
  return shown
}

/**
 * A color made for white paper on a dark card. White becomes the card, black the ink, and all between turns around with its hue.
 * Every contrast is raised to the same power, so whatever two colors stand on each other, they keep their share of it.
 * That is why no color may get a rule of its own here: a label and its box would then no longer fit together.
 */
function inverted(rgb: Channels, theme: PlotTheme) {
  const [card, ink] = [luminanceOf(channels(theme.surfaceElevated) ?? [0, 0, 0]), luminanceOf(channels(theme.strongInk) ?? [255, 255, 255])]
  const power = Math.log(Math.max(1, ink / card)) / Math.log(CONTRAST_ON_PAPER)
  return withLuminance(rgb, card * (1.05 / luminanceOf(rgb)) ** power)
}

/** Colors of a list repeat a lot, once per point. */
const adapted = new Map<string, string>()
const MAX_ADAPTED = 5000

/** A color of a figure made for white paper in the app: turned around on a dark card, on a light one only pure black and white take the app's tones. */
function adaptedColor(color: string, theme: PlotTheme) {
  const key = `${theme.isLight}|${theme.surfaceElevated}|${theme.strongInk}|${color}`
  const known = adapted.get(key)
  if (known !== undefined) return known
  const rgb = channels(color) ?? otherChannels(color)
  const sum = rgb ? rgb[0] + rgb[1] + rgb[2] : NaN
  let shown = color
  if (rgb && rgb[3] > 0) {
    const tone = color.toLowerCase() === TEMPLATE_INK || sum === 0 ? theme.strongInk : sum === 765 ? theme.surfaceElevated : null
    const target = tone ? channels(tone)?.slice(0, 3) : theme.isLight ? null : inverted(rgb, theme)
    if (target) shown = rgb[3] < 1 ? `rgba(${target.join(", ")}, ${rgb[3]})` : `rgb(${target.join(", ")})`
  }
  if (adapted.size >= MAX_ADAPTED) adapted.clear()
  adapted.set(key, shown)
  return shown
}

const isObject = (value: unknown): value is PlotLayout => Boolean(value) && typeof value === "object" && !Array.isArray(value) && !ArrayBuffer.isView(value)

/** Whether a trace fills its subplot with the colors of a scale. */
function isField({ type, contours }: PlotLayout) {
  if (typeof type !== "string") return false
  if (type.includes("contour")) return !["lines", "none"].includes(String(entry(contours)?.coloring))
  return /^(heatmap|histogram2d|image)/.test(type)
}

/** Whether a trace, shape or annotation with these axes stands on such a field. */
type StandsOnField = (x: unknown, y: unknown, mayTakePaper?: boolean) => boolean

function fieldsOf(traces: readonly PlotLayout[], layout: PlotLayout = {}): StandsOnField {
  // An axis laid over another one, like a second y axis, covers the same place
  const axisOf = (reference: unknown, axis: string) => {
    const own = String(reference ?? axis).replace(" domain", "")
    const below = entry(layout[`${own[0]}axis${own.slice(1)}`])?.overlaying
    return typeof below === "string" && below !== "free" ? below : own
  }
  const fields = traces.filter(isField).map(({ xaxis, yaxis }) => [axisOf(xaxis, "x"), axisOf(yaxis, "y")])
  return (x, y, mayTakePaper = false) => fields.some(([fieldX, fieldY]) => {
    const [ownX, ownY] = [axisOf(x, "x"), axisOf(y, "y")]
    // A line across the whole plot stands on "paper" in one direction
    return (ownX === fieldX && (ownY === fieldY || (mayTakePaper && ownY === "paper"))) || (mayTakePaper && ownX === "paper" && ownY === fieldY)
  })
}

/** Whether the marks of a trace are colored by a scale, so that text on them must stay as well. */
function hasScaledMarks(trace: PlotLayout) {
  const marker = entry(trace.marker) ?? {}
  return "colorscale" in marker || "coloraxis" in marker
    || [marker.color, marker.colors].some((colors) => isObject(colors) || (Array.isArray(colors) && typeof colors[0] === "number"))
}

/** Whether the text of a trace is written beside its marks, on the ground. */
const isTextBeside = ({ textposition, mode }: PlotLayout) => /outside|top|bottom|left|right/.test(String(textposition))
  || (typeof mode === "string" && !mode.includes("markers"))

/** What stays as written, but no object of the figure itself: Plotly writes the changes of buttons and frames into what it is given. */
function copied<T>(part: T): T {
  if (Array.isArray(part)) return (part.some(isObject) ? part.map(copied) : part) as T
  return isObject(part) ? Object.fromEntries(Object.entries(part).map(([key, value]) => [key, copied(value)])) as T : part
}

/** Whether a key holds colors; `marker.colors` are those of a pie's slices. */
const isColorKey = (key: string, parent: string) => key.endsWith("color") || key === "colorway" || (key === "colors" && parent === "marker")

/** Every color of a part of a figure adapted, except color scales and what stands on one. */
function withColors<T>(part: T, theme: PlotTheme, standsOnField: StandsOnField, parent = ""): T {
  if (Array.isArray(part)) {
    // Data arrays hold plain values and can be huge: only lists of objects are entered
    return (part.some(isObject) ? part.map((item) => withColors(item, theme, standsOnField, parent)) : part) as T
  }
  if (!isObject(part)) return part
  return Object.fromEntries(Object.entries(part).map(([key, value]) => {
    if (key.includes("colorscale")) return [key, value]
    if (key === "annotations" || key === "shapes") {
      // The annotations of a 3D scene have no axes and stand on none of these
      const isOnField = (item: unknown) => !parent.startsWith("scene") && isObject(item) && standsOnField(item.xref, item.yref, key === "shapes")
      if (Array.isArray(value)) return [key, value.map((item) => isOnField(item) ? copied(item) : withColors(item, theme, standsOnField, key))]
    }
    if (!isColorKey(key, parent)) return [key, withColors(value, theme, standsOnField, key)]
    // A table's colors are lists of columns, which are lists again
    const mapped = (item: unknown): unknown => Array.isArray(item) ? item.map(mapped) : typeof item === "string" ? adaptedColor(item, theme) : item
    return [key, mapped(value)]
  })) as T
}

/** A trace adapted; `whole` has the type and axes that a frame leaves out. */
function withTraceColors(trace: unknown, whole: PlotLayout, theme: PlotTheme, standsOnField: StandsOnField) {
  if (!isObject(trace)) return trace
  const colorbars = (part: PlotLayout | undefined) => isObject(part?.colorbar) ? { colorbar: withColors(part.colorbar, theme, standsOnField) } : {}
  // Its color bar stands beside the plot, on the card
  if (standsOnField(whole.xaxis, whole.yaxis) && !NOT_CARTESIAN.test(String(whole.type))) {
    const kept = copied(trace)
    return { ...kept, ...colorbars(trace), ...(isObject(kept.marker) ? { marker: { ...kept.marker, ...colorbars(entry(trace.marker)) } } : {}) }
  }
  const shown = withColors(trace, theme, standsOnField)
  const kept = !hasScaledMarks(whole) || isTextBeside(whole) ? [] : ["textfont", "insidetextfont"].filter((key) => key in trace)
  // Plotly moves the text of a short bar beside it, onto the card
  const beside = kept.includes("textfont") && /^(bar|funnel)$/.test(String(whole.type))
    ? { outsidetextfont: { ...entry(shown.textfont), ...entry(shown.outsidetextfont) } } : {}
  return { ...shown, ...beside, ...Object.fromEntries(kept.map((key) => [key, copied(trace[key])])) }
}

/** Traces without `xaxis` and `yaxis`, which would otherwise count as standing on the first ones. */
const NOT_CARTESIAN = /3d$|^(surface|cone|streamtube|volume|isosurface|pie|sunburst|treemap|icicle|funnelarea|table|sankey|indicator|parcoords|parcats)$|geo|mapbox|(scatter|choropleth|density)map|polar|ternary|smith/

/** What a script wrote of a figure. */
export interface WrittenFigure { data?: unknown[]; layout?: PlotLayout; frames?: unknown[] }

/**
 * A figure made for white paper in the colors of the app's theme.
 * Color scales and color bars stay as written, for their colors encode data, and so does all that is drawn or written on them.
 */
export function withAppColors({ data, layout, frames }: WrittenFigure, theme: PlotTheme): WrittenFigure {
  const traces = (data ?? []).map((trace) => isObject(trace) ? trace : {})
  const standsOnField = fieldsOf(traces, layout)
  return {
    data: data?.map((trace, index) => withTraceColors(trace, traces[index], theme, standsOnField)),
    layout: layout && withColors(layout, theme, standsOnField),
    frames: frames?.map((frame) => {
      if (!isObject(frame)) return frame
      const targets = Array.isArray(frame.traces) ? frame.traces : []
      const shown = withColors({ ...frame, data: undefined }, theme, standsOnField)
      return "data" in frame && Array.isArray(frame.data)
        ? { ...shown, data: frame.data.map((trace, index) => withTraceColors(trace, { ...traces[Number(targets[index] ?? index)], ...entry(trace) }, theme, standsOnField)) }
        : shown
    }),
  }
}

/** Red, green, blue and alpha of any CSS color, each 0 to 255; null without a canvas. */
function pixelOf(color: string) {
  const context = document.createElement("canvas").getContext("2d", { willReadFrequently: true })
  if (!context) return null
  context.fillStyle = color
  context.fillRect(0, 0, 1, 1)
  return context.getImageData(0, 0, 1, 1).data
}

/** An opaque CSS color as rgb(), the one notation Plotly's own color code and its WebGL scenes both read. */
function asRgb(color: string) {
  const pixel = color && pixelOf(color)
  return pixel ? `rgb(${pixel[0]}, ${pixel[1]}, ${pixel[2]})` : color
}

/** The app theme from the document's CSS variables. */
export function readPlotTheme(isLight: boolean): PlotTheme {
  const style = getComputedStyle(document.documentElement)
  return {
    isLight,
    ink: asRgb(style.getPropertyValue("--ink-muted").trim()),
    strongInk: asRgb(style.getPropertyValue("--ink").trim()),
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

/** A layout, its colors already adapted, over themed defaults. Sizing, transparent backgrounds, axis and control colors are always themed. */
export function themedPlotLayout(modelLayout: PlotLayout, theme: PlotTheme, size: { width: number; height: number } | null): PlotLayout {
  const { ink, inkFaint, surfaceElevated, grid, sansFont } = theme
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

/** A plot outside the app, e.g. in a report: on white, whatever theme the app has. As `_paper_layout` of `plot_image.py` draws it. */
const REPORT_THEME: PlotTheme = {
  isLight: true, ink: "#2b2926", strongInk: "#000000", inkFaint: "#a8a49c", surfaceElevated: "#ffffff", grid: "#e1dfda", traceLimits: [0, 1], sansFont: "Outfit, system-ui, sans-serif",
}

/** The figure as Plotly holds it now, with everything the user changed in it. */
export interface DrawnFigure { data?: unknown[]; layout?: PlotLayout }

/** Whether two parts of a figure are the same; encoded numbers are compared as their text. */
function isSame(one: unknown, other: unknown): boolean {
  if (Object.is(one, other)) return true
  if (Array.isArray(one) && Array.isArray(other)) return one.length === other.length && one.every((item, index) => isSame(item, other[index]))
  if (!isObject(one) || !isObject(other)) return false
  const keys = new Set([...Object.keys(one), ...Object.keys(other)])
  return [...keys].every((key) => isSame(one[key], other[key]))
}

/** Notes which written color each themed one stands for. */
function collectColors(written: unknown, themed: unknown, colors: Map<string, string>) {
  if (typeof written === "string" && typeof themed === "string") {
    if (written !== themed && !colors.has(themed)) colors.set(themed, written)
  } else if (written && themed && typeof written === "object" && typeof themed === "object" && !ArrayBuffer.isView(written) && written !== themed) {
    for (const [key, value] of Object.entries(written)) collectColors(value, (themed as PlotLayout)[key], colors)
  }
}

/** A changed value with the colors the app adapted turned back into the written ones. */
function inWrittenColors(value: unknown, colors: Map<string, string>): unknown {
  if (typeof value === "string") return colors.get(value) ?? value
  if (Array.isArray(value)) return value.some((item) => typeof item !== "number") ? value.map((item) => inWrittenColors(item, colors)) : value
  if (!isObject(value) || "bdata" in value) return value
  return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, inWrittenColors(item, colors)]))
}

/** `written` with every change between `given`, what Plotly was given to draw, and `drawn`, what it holds now. */
function withChanges(written: unknown, given: unknown, drawn: unknown, colors: Map<string, string>): unknown {
  if (isSame(given, drawn)) return written
  if (Array.isArray(given) && Array.isArray(drawn) && given.length === drawn.length && drawn.every(isObject)) {
    return drawn.map((item, index) => withChanges((written as unknown[] | undefined)?.[index], given[index], item, colors))
  }
  if (!isObject(given) || !isObject(drawn) || "bdata" in given || "bdata" in drawn) return inWrittenColors(drawn, colors)
  const writtenPart = isObject(written) ? written : {}
  return Object.fromEntries(Object.keys(drawn)
    .map((key) => [key, withChanges(writtenPart[key], given[key], drawn[key], colors)] as const)
    .filter(([, value]) => value !== undefined))
}

/**
 * The figure in the colors it was written in, showing what the user sees of it.
 * Plotly writes every change of the user into its own copy (zoom, camera, legend, buttons, sliders, frames), so the export takes over
 * all that differs from what it was given to draw, instead of a list of known changes.
 */
export function reportFigure(figure: WrittenFigure, drawn: DrawnFigure, theme: PlotTheme, size: { width: number; height: number }) {
  const written = { data: figure.data ?? [], layout: withoutModelSizing(figure.layout), frames: figure.frames }
  const colors = new Map<string, string>()
  const themed = withAppColors(written, theme)
  collectColors(written, themed, colors)
  const data = withChanges(written.data, themed.data, drawn.data ?? themed.data, colors) as unknown[]
  const layout = withChanges(written.layout, themedPlotLayout(themed.layout ?? {}, theme, size), drawn.layout ?? {}, colors) as PlotLayout
  return { data, layout: { ...themedPlotLayout(withoutModelSizing(layout), REPORT_THEME, size), paper_bgcolor: "#ffffff" } }
}
