// The user's own theme: turns one hue, an accent strength, a tint and two surface levels per mode into the app's colors.
// - Provides `themeColors` (one mode's colors), `applyCustomTheme` (shows a theme on `<html>`) and the presets
// - A theme overrides the `--gc-<mode>-*` variables of `packages/chat-ui/src/palette.css` for both modes at once, so the
//   `.light` class alone still switches modes. No theme (null) overrides nothing: the app's own look is the stylesheet's
// - Text, status and code colors move away from the surfaces until they read on the hardest one
// - Everything is computed in OKLCH and kept inside sRGB, so the contrast computed is the contrast drawn
import type { UserSettingsData } from "@/lib/client"
import type { ThemeName } from "@/lib/palette"
import { removeStorage, writeStorage } from "@/lib/storage"

export type CustomTheme = NonNullable<UserSettingsData["custom_theme"]>
/** Lightness in percent, chroma, hue in degrees. */
export type Oklch = readonly [lightness: number, chroma: number, hue: number]

/** Browser key of the active theme's derived variables; `app/layout.tsx` sets them before the first paint. */
export const CUSTOM_THEME_CACHE_KEY = "custom-theme-variables"

/** Range of both surface levels. The middle grays between the modes are left out: no text color reads well on them. */
export const LEVEL_RANGE: Record<ThemeName, { min: number; max: number }> = { dark: { min: 0, max: 45 }, light: { min: 65, max: 100 } }

/** The app's own look, as the values the controls start from. */
export const DEFAULT_THEME: CustomTheme = { hue: 70, chroma: 0, tint: 0, dark: { low: 9, high: 21 }, light: { low: 96.5, high: 99.8 } }

/** Accent strength a hue starts with when there was no accent. */
export const PASTEL_CHROMA = 45

export const ACCENTS: { name: string; hue: number }[] = [
  { name: "Rose", hue: 10 }, { name: "Coral", hue: 32 }, { name: "Peach", hue: 58 }, { name: "Honey", hue: 85 },
  { name: "Lime", hue: 120 }, { name: "Sage", hue: 150 }, { name: "Mint", hue: 172 }, { name: "Lagoon", hue: 205 },
  { name: "Sky", hue: 235 }, { name: "Periwinkle", hue: 275 }, { name: "Lavender", hue: 305 }, { name: "Orchid", hue: 335 },
]

const preset = (hue: number, chroma: number, tint: number, dark: [number, number], light: [number, number]): CustomTheme =>
  ({ hue, chroma, tint, dark: { low: dark[0], high: dark[1] }, light: { low: light[0], high: light[1] } })

export const PRESETS: { name: string; theme: CustomTheme }[] = [
  { name: "Ember", theme: preset(45, 55, 35, [10, 23], [95, 99.5]) },
  { name: "Honey", theme: preset(85, 55, 35, [10, 23], [95.5, 99.8]) },
  { name: "Forest", theme: preset(155, 40, 45, [11, 24], [94.5, 99]) },
  { name: "Lagoon", theme: preset(215, 50, 50, [12, 26], [95, 99.5]) },
  { name: "Midnight", theme: preset(265, 60, 80, [6, 19], [94, 99]) },
  { name: "Lavender", theme: preset(305, 45, 45, [13, 27], [95, 99.5]) },
  { name: "Rosewood", theme: preset(10, 45, 45, [11, 24], [95, 99.5]) },
  { name: "Black", theme: preset(235, 50, 0, [0, 15], [97, 100]) },
]

const TEXT_ROLES = ["ink", "ink-muted", "ink-subtle", "ink-faint"] as const
const STATUS_ROLES = ["danger", "warning", "working", "diff-added", "diff-removed", "git-modified", "pdf-link"] as const
type FittedRole = (typeof TEXT_ROLES)[number] | (typeof STATUS_ROLES)[number]

interface ModePalette {
  surfaceHue: number
  surfaceChroma: readonly [paper: number, surface: number, elevated: number]
  /** Where the middle level sits between the lowest (0) and the highest (1). */
  split: number
  /** Added to the lowest level for `--overlay`. */
  overlayStep: number
  overlayChroma: number
  tintChroma: number
  accentLightness: number
  linkLightness: number
  roles: Record<FittedRole, Oklch>
}

/** The values of `palette.css` a theme is derived from; `customTheme.test.ts` holds the two together. */
export const BASE: Record<ThemeName, ModePalette> = {
  dark: {
    surfaceHue: 70, surfaceChroma: [0.006, 0.007, 0.008], split: 0.7, overlayStep: 1.5, overlayChroma: 0.005,
    tintChroma: 0.04, accentLightness: 80, linkLightness: 80,
    roles: {
      ink: [94, 0.01, 75], "ink-muted": [75, 0.013, 70], "ink-subtle": [59, 0.012, 65], "ink-faint": [48, 0.01, 60],
      danger: [68, 0.2, 25], warning: [85, 0.15, 90], working: [74, 0.13, 250], "diff-added": [76, 0.16, 150], "diff-removed": [73, 0.17, 25],
      "git-modified": [76, 0.12, 80], "pdf-link": [58.6, 0.094, 273],
    },
  },
  light: {
    surfaceHue: 85, surfaceChroma: [0.007, 0.004, 0.0025], split: 0.606, overlayStep: -0.5, overlayChroma: 0.015,
    tintChroma: 0.028, accentLightness: 74, linkLightness: 52,
    roles: {
      ink: [30, 0.012, 85], "ink-muted": [46, 0.012, 85], "ink-subtle": [58, 0.01, 85], "ink-faint": [72, 0.008, 85],
      danger: [52, 0.22, 25], warning: [58, 0.14, 80], working: [50, 0.15, 250], "diff-added": [43, 0.13, 150], "diff-removed": [48, 0.19, 25],
      "git-modified": [76, 0.12, 80], "pdf-link": [58.6, 0.094, 273],
    },
  },
}

const MAX_ACCENT_CHROMA = 0.2
/** A readable link stays below this, a more vivid one glares in running text. */
const MAX_LINK_CHROMA = 0.15
const READABLE = 4.5
const GRID_INK_SHARE = 0.12

type Channels = [red: number, green: number, blue: number]

function toOklab([lightness, chroma, hue]: Oklch): Channels {
  const angle = hue * Math.PI / 180
  return [lightness / 100, chroma * Math.cos(angle), chroma * Math.sin(angle)]
}

/** Linear sRGB, outside 0 to 1 when the screen cannot show the color. */
function oklabToLinear([lightness, a, b]: Channels): Channels {
  const long = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
  const medium = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
  const short = (lightness - 0.0894841775 * a - 1.291485548 * b) ** 3
  return [
    4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short,
    -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short,
    -0.0041960863 * long - 0.7034186147 * medium + 1.707614701 * short,
  ]
}

const clamp = (value: number, min: number, max: number) => Math.min(max, Math.max(min, value))

function luminance(color: Oklch): number {
  const [red, green, blue] = oklabToLinear(toOklab(color)).map((channel) => clamp(channel, 0, 1))
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue
}

/** WCAG contrast of two colors, 1 to 21. */
export function contrast(one: Oklch, other: Oklch): number {
  const [first, second] = [luminance(one), luminance(other)]
  return (Math.max(first, second) + 0.05) / (Math.min(first, second) + 0.05)
}

/** The color with the most chroma up to `chroma` that sRGB can show. */
export function inGamut(lightness: number, chroma: number, hue: number): Oklch {
  let shown = chroma
  while (shown > 0 && oklabToLinear(toOklab([lightness, shown, hue])).some((channel) => channel < -0.0005 || channel > 1.0005)) shown -= 0.002
  return [lightness, Math.max(0, shown), hue]
}

export const toCss = ([lightness, chroma, hue]: Oklch) => `oklch(${+lightness.toFixed(2)}% ${+chroma.toFixed(4)} ${+hue.toFixed(1)})`

/** sRGB channels from 0 to 255 of an OKLab color. */
function toBytes(oklab: Channels): number[] {
  return oklabToLinear(oklab).map((channel) => {
    const linear = clamp(channel, 0, 1)
    return Math.round(255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055))
  })
}

const weakestContrast = (color: Oklch, surfaces: readonly Oklch[]) => Math.min(...surfaces.map((surface) => contrast(color, surface)))

/** The color moved away from the surfaces, lighter in dark mode and darker in light mode, until it reaches `ratio` on each. */
function fit([start, chroma, hue]: Oklch, ratio: number, surfaces: readonly Oklch[], mode: ThemeName): Oklch {
  const step = mode === "dark" ? 0.5 : -0.5
  let lightness = start
  // Untouched where it reads already: some of the app's own colors lie just outside sRGB
  let color: Oklch = [start, chroma, hue]
  while (lightness > 0 && lightness < 100 && weakestContrast(color, surfaces) < ratio) {
    lightness = clamp(lightness + step, 0, 100)
    color = inGamut(lightness, chroma, hue)
  }
  return color
}

type Surfaces = readonly [paper: Oklch, surface: Oklch, elevated: Oklch]

function surfacesOf(theme: CustomTheme, mode: ThemeName): Surfaces {
  const { surfaceHue, surfaceChroma, split, tintChroma } = BASE[mode]
  const { low, high } = theme[mode]
  const level = (lightness: number, ownChroma: number): Oklch => theme.tint > 0
    ? inGamut(lightness, Math.max(ownChroma, theme.tint / 100 * tintChroma), theme.hue)
    : [lightness, ownChroma, surfaceHue]
  return [level(low, surfaceChroma[0]), level(low + (high - low) * split, surfaceChroma[1]), level(high, surfaceChroma[2])]
}

/** What each role must reach on every surface: readable text at least 4.5, roles that are fainter on purpose what they have in the app's own look. */
const FLOORS = Object.fromEntries((["dark", "light"] as const).map((mode) => {
  const surfaces = surfacesOf(DEFAULT_THEME, mode)
  const own = (role: FittedRole) => weakestContrast(BASE[mode].roles[role], surfaces)
  return [mode, {
    ink: 7,
    "ink-muted": READABLE,
    "ink-subtle": Math.min(READABLE, own("ink-subtle")),
    "ink-faint": own("ink-faint"),
    ...Object.fromEntries(STATUS_ROLES.map((role) => [role, Math.min(READABLE, own(role))])),
  }]
})) as Record<ThemeName, Record<FittedRole, number>>

/** What code comments reach at least; the scheme sets them back on purpose. */
const QUIET_CODE = 2.6
/** About the most vivid color of the code scheme. */
const VIVID_CODE_CHROMA = 0.2
const CODE_HUES = Array.from({ length: 24 }, (_, index) => index * 15)

export interface Accent {
  /** Fill of the send button and the tint of selected text. */
  fill: Oklch
  /** Readable on `fill`. */
  on: Oklch
  /** Readable on every surface: links and focus. */
  text: Oklch
}

export interface ThemeColors {
  surfaces: Surfaces
  roles: Record<FittedRole, Oklch>
  /** Null without an accent. */
  accent: Accent | null
}

/** The accent's fill at a strength of 0 to 100 percent. */
export const accentFill = (mode: ThemeName, chroma: number, hue: number) => inGamut(BASE[mode].accentLightness, chroma / 100 * MAX_ACCENT_CHROMA, hue)

function accentOf({ hue, chroma }: CustomTheme, surfaces: Surfaces, mode: ThemeName): Accent | null {
  if (chroma === 0) return null
  const fill = accentFill(mode, chroma, hue)
  const [dark, light]: Oklch[] = [[16, 0.01, hue], [99, 0, 0]]
  return {
    fill,
    on: contrast(dark, fill) > contrast(light, fill) ? dark : light,
    text: fit([BASE[mode].linkLightness, Math.min(chroma / 100 * MAX_ACCENT_CHROMA, MAX_LINK_CHROMA), hue], READABLE, surfaces, mode),
  }
}

/** The colors `theme` gives one mode. */
export function themeColors(theme: CustomTheme, mode: ThemeName): ThemeColors {
  const surfaces = surfacesOf(theme, mode)
  const { roles } = BASE[mode]
  const fitted = (role: FittedRole, hue: number) => fit([roles[role][0], roles[role][1], hue], FLOORS[mode][role], surfaces, mode)
  return {
    surfaces,
    roles: Object.fromEntries([
      ...TEXT_ROLES.map((role) => [role, fitted(role, theme.tint > 0 ? theme.hue : roles[role][2])]),
      ...STATUS_ROLES.map((role) => [role, fitted(role, roles[role][2])]),
    ]) as Record<FittedRole, Oklch>,
    accent: accentOf(theme, surfaces, mode),
  }
}

/** The CSS variables that show `theme`, for both modes. */
export function themeVariables(theme: CustomTheme): Record<string, string> {
  const variables: Record<string, string> = {}
  for (const mode of ["dark", "light"] as const) {
    const set = (name: string, value: string) => { variables[`--gc-${mode}-${name}`] = value }
    const { surfaces, roles, accent } = themeColors(theme, mode)
    const [paper, surface, elevated] = surfaces
    const { overlayStep, overlayChroma } = BASE[mode]
    set("paper", toCss(paper))
    set("surface", toCss(surface))
    set("surface-elevated", toCss(elevated))
    set("overlay", toCss(inGamut(clamp(paper[0] + overlayStep, 0, 100), Math.max(paper[1], overlayChroma), paper[2])))
    for (const [role, color] of Object.entries(roles)) set(role, toCss(color))
    // Plotly and the Jupyter toolkit read no oklch()
    const ink = toOklab(roles.ink)
    set("chart-grid", `rgb(${toBytes(toOklab(elevated).map((channel, index) => channel + (ink[index] - channel) * GRID_INK_SHARE) as Channels).join(", ")})`)
    set("notebook-paper", `#${toBytes(toOklab(paper)).map((byte) => byte.toString(16).padStart(2, "0")).join("")}`)
    // The code scheme is the user's own and may change on the server, so CSS only holds its lightness to these limits
    set("code-limit", codeLimit(READABLE, VIVID_CODE_CHROMA, surfaces, mode))
    set("code-limit-quiet", codeLimit(QUIET_CODE, 0, surfaces, mode))
    if (!accent) continue
    set("accent", toCss(accent.fill))
    set("accent-on", toCss(accent.on))
    set("accent-text", toCss(accent.text))
  }
  return variables
}

/** The lightness, 0 to 1, from which code of any hue reaches `ratio` on every surface: at one lightness, vivid colors read worse in some hues than gray. */
function codeLimit(ratio: number, chroma: number, surfaces: Surfaces, mode: ThemeName): string {
  // The surface that text of this mode reads worst on: the search leaves it towards the text's side
  const hardest = mode === "dark" ? surfaces[2] : surfaces[0]
  const step = mode === "dark" ? 0.5 : -0.5
  let lightness = hardest[0]
  const end = mode === "dark" ? 100 : 0
  while (lightness !== end && CODE_HUES.some((hue) => contrast([lightness, chroma, hue], hardest) < ratio)) lightness = clamp(lightness + step, 0, 100)
  return (lightness / 100).toFixed(3)
}

/** How long a theme must rest before consumers that redraw expensively follow it. */
const SETTLE_MS = 150
let settling: ReturnType<typeof setTimeout> | undefined

/**
 * Shows `theme` on `<html>`, null the app's own look. The stylesheet follows at once.
 *
 * `data-palette` changes only once the colors rest: diagrams, plots and terminals redraw on it (`hooks/usePaletteKey.ts`).
 */
export function applyCustomTheme(theme: CustomTheme | null) {
  if (typeof document === "undefined") return
  const root = document.documentElement
  const variables = theme ? themeVariables(theme) : {}
  for (const name of Array.from(root.style)) if (name.startsWith("--gc-") && !(name in variables)) root.style.removeProperty(name)
  for (const [name, value] of Object.entries(variables)) root.style.setProperty(name, value)
  root.toggleAttribute("data-custom-theme", theme !== null)
  root.toggleAttribute("data-accent", theme !== null && theme.chroma > 0)
  clearTimeout(settling)
  settling = setTimeout(() => { root.dataset.palette = theme ? JSON.stringify(theme) : "" }, SETTLE_MS)
}

/** Keeps the derived variables in this browser, for the startup script. */
export function rememberCustomTheme(theme: CustomTheme | null) {
  if (theme) writeStorage(CUSTOM_THEME_CACHE_KEY, JSON.stringify({ variables: themeVariables(theme), accent: theme.chroma > 0 }))
  else removeStorage(CUSTOM_THEME_CACHE_KEY)
}
