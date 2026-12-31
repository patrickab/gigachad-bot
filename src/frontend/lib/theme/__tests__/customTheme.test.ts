import { readFileSync } from "node:fs"
import { afterEach, describe, expect, it, vi } from "vitest"
import { DARK_PAPER_HEX } from "@/lib/palette"
import { BASE, DEFAULT_THEME, LEVEL_RANGE, PRESETS, applyCustomTheme, contrast, themeColors, themeVariables, toCss, type CustomTheme } from "../customTheme"

const palette = readFileSync("packages/chat-ui/src/palette.css", "utf8")
const declared = (name: string) => new RegExp(`${name}: ([^;]+);`).exec(palette)?.[1]
const numbers = (css: string | undefined) => css?.match(/\d+(\.\d+)?/g)?.map(Number)

/** The code scheme's `--nb-syn-*` and `--md-link-url` colors: the stylesheet lists the dark ones first. */
const scheme = [...readFileSync("packages/chat-ui/src/scheme.css", "utf8").matchAll(/--(nb-syn-[a-z]+|md-link-url): (#[0-9a-f]{6});/g)].map(([, name, hex]) => ({ name, color: hexToOklch(hex) }))
const schemeOf = { dark: scheme.slice(0, scheme.length / 2), light: scheme.slice(scheme.length / 2) }

function hexToOklch(hex: string): [number, number, number] {
  const [red, green, blue] = [1, 3, 5].map((start) => parseInt(hex.slice(start, start + 2), 16) / 255).map((value) => value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4)
  const long = Math.cbrt(0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue)
  const medium = Math.cbrt(0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue)
  const short = Math.cbrt(0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue)
  const a = 1.9779984951 * long - 2.428592205 * medium + 0.4505937099 * short
  const b = 0.0259040371 * long + 0.7827717662 * medium - 0.808675766 * short
  return [100 * (0.2104542553 * long + 0.793617785 * medium - 0.0040720468 * short), Math.hypot(a, b), (Math.atan2(b, a) * 180 / Math.PI + 360) % 360]
}

/** Reproducible numbers from 0 to 1. */
function randomNumbers(seed: number) {
  let state = seed
  return () => (state = state * 16807 % 2147483647) / 2147483647
}

function randomTheme(random: () => number): CustomTheme {
  const levels = ({ min, max }: { min: number; max: number }) => {
    const [low, high] = [random(), random()].map((share) => min + share * (max - min)).sort((one, other) => one - other)
    return { low, high }
  }
  return { hue: random() * 359, chroma: random() * 100, tint: random() * 100, dark: levels(LEVEL_RANGE.dark), light: levels(LEVEL_RANGE.light) }
}

describe.each(["dark", "light"] as const)("custom theme, %s", (mode) => {
  it("derives from the colors the palette declares", () => {
    for (const [role, color] of Object.entries(BASE[mode].roles)) expect(numbers(declared(`--gc-${mode}-${role}`)), role).toEqual([...color])
  })

  it("derives from the surfaces the palette declares", () => {
    const { surfaceHue, surfaceChroma, overlayStep, overlayChroma } = BASE[mode]
    const { low, high } = DEFAULT_THEME[mode]
    const { surfaces } = themeColors(DEFAULT_THEME, mode)
    const names = ["paper", "surface", "surface-elevated"]
    names.forEach((name, index) => {
      const css = declared(`--gc-${mode}-${name}`)
      expect(numbers(css)?.slice(-2), name).toEqual([surfaceChroma[index], surfaceHue])
      if (mode === "light") expect(surfaces[index][0], name).toBeCloseTo(numbers(css)![0], 2)
    })
    expect(numbers(declared(`--gc-${mode}-overlay`))).toEqual([low + overlayStep, overlayChroma, surfaceHue])
    if (mode === "dark") {
      expect(numbers(declared("--gc-dark-level-low"))).toEqual([low])
      expect(numbers(declared("--gc-dark-level-high"))).toEqual([high])
      expect(numbers(declared("--gc-dark-level-split"))).toEqual([BASE.dark.split])
    }
  })

  it("derives the code surface the palette declares, and shows it", () => {
    const { codeSurface } = themeColors(DEFAULT_THEME, mode)
    const { high } = DEFAULT_THEME[mode]
    if (mode === "light") expect(declared("--gc-light-code-surface")).toBe("var(--gc-light-paper)")
    else expect(declared("--gc-dark-code-surface")).toBe(`oklch(calc(var(--gc-dark-level-high) + ${codeSurface[0] - high}%) ${codeSurface[1]} ${codeSurface[2]})`)
    expect(themeVariables(DEFAULT_THEME)[`--gc-${mode}-code-surface`]).toBe(toCss(codeSurface))
  })

  it("gives the default levels the app's own surfaces and text", () => {
    const { surfaces, roles, accent } = themeColors(DEFAULT_THEME, mode)
    expect(roles).toEqual(BASE[mode].roles)
    expect(accent).toBeNull()
    const { low, high } = DEFAULT_THEME[mode]
    expect(surfaces[0]).toEqual([low, BASE[mode].surfaceChroma[0], BASE[mode].surfaceHue])
    expect(surfaces[2]).toEqual([high, BASE[mode].surfaceChroma[2], BASE[mode].surfaceHue])
  })

  it("keeps text, links and status colors readable on every surface of any theme", () => {
    const random = randomNumbers(7)
    const extremes: CustomTheme[] = [{ ...DEFAULT_THEME, chroma: 100, tint: 100, dark: { low: 0, high: 45 }, light: { low: 65, high: 100 } }]
    for (const theme of [...PRESETS.map((preset) => preset.theme), ...extremes, ...Array.from({ length: 200 }, () => randomTheme(random))]) {
      const { surfaces, roles, accent } = themeColors(theme, mode)
      for (const surface of surfaces) {
        // Black on the darkest light level reaches 6.4
        expect(contrast(roles.ink, surface)).toBeGreaterThan(6.4)
        for (const color of [roles["ink-muted"], roles.danger, roles.working, accent?.text ?? roles.ink]) expect(contrast(color, surface)).toBeGreaterThanOrEqual(mode === "dark" || color !== roles.danger ? 4.5 : 4.4)
      }
      if (accent) expect(contrast(accent.on, accent.fill)).toBeGreaterThanOrEqual(4.5)
    }
  })

  it("keeps changed files and PDF links as readable as in the app's own look", () => {
    const { min, max } = LEVEL_RANGE[mode]
    const weakest = (theme: CustomTheme, role: "git-modified" | "pdf-link") => {
      const { surfaces, roles } = themeColors(theme, mode)
      return Math.min(...surfaces.map((surface) => contrast(roles[role], surface)))
    }
    for (const role of ["git-modified", "pdf-link"] as const) {
      const floor = Math.min(4.5, weakest(DEFAULT_THEME, role))
      for (let level = min; level <= max; level++) expect(weakest({ ...DEFAULT_THEME, [mode]: { low: level, high: level } }, role), `${role} at ${level}`).toBeGreaterThanOrEqual(floor - 0.001)
    }
  })

  it("keeps the code scheme readable at every level, comments fainter than the rest", () => {
    expect(schemeOf[mode].length).toBeGreaterThan(9)
    const { min, max } = LEVEL_RANGE[mode]
    for (const theme of [...PRESETS.map((preset) => preset.theme), ...Array.from({ length: max - min + 1 }, (_, index) => ({ ...DEFAULT_THEME, [mode]: { low: min + index, high: min + index } }))]) {
      const variables = themeVariables(theme)
      for (const { name, color: [lightness, chroma, hue] } of schemeOf[mode]) {
        const isQuiet = name === "nb-syn-comment" || name === "md-link-url"
        const limit = 100 * Number(variables[`--gc-${mode}-code-limit${isQuiet ? "-quiet" : ""}`])
        const shown = mode === "dark" ? Math.max(lightness, limit) : Math.min(lightness, limit)
        const { surfaces, codeSurface } = themeColors(theme, mode)
        for (const surface of [...surfaces, codeSurface]) expect(contrast([shown, chroma, hue], surface), `${name} at ${JSON.stringify(theme[mode])}`).toBeGreaterThanOrEqual(isQuiet ? 2.5 : 4.45)
      }
    }
  })
})

it("gives the phone UI and the installed app the dark palette's paper as theme color", () => {
  const paper = themeVariables(DEFAULT_THEME)["--gc-dark-notebook-paper"]
  const manifest = JSON.parse(readFileSync("public/manifest.webmanifest", "utf8"))
  expect({ page: DARK_PAPER_HEX, manifest: manifest.theme_color, splash: manifest.background_color }).toEqual({ page: paper, manifest: paper, splash: paper })
})

describe("applyCustomTheme", () => {
  afterEach(() => { vi.useRealTimers() })

  it("overrides the palette on the document and leaves nothing behind without a theme", () => {
    vi.useFakeTimers()
    const root = document.documentElement
    const theme = PRESETS[0].theme
    applyCustomTheme(theme)
    expect(root.style.getPropertyValue("--gc-dark-paper")).toBe(toCss(themeColors(theme, "dark").surfaces[0]))
    expect(root.hasAttribute("data-accent")).toBe(true)
    applyCustomTheme({ ...theme, chroma: 0 })
    expect(root.hasAttribute("data-accent")).toBe(false)
    expect(root.style.getPropertyValue("--gc-dark-accent")).toBe("")
    applyCustomTheme(null)
    expect(root.style.length).toBe(0)
    expect(root.hasAttribute("data-custom-theme")).toBe(false)
  })

  it("gives consumers without oklch() plain colors", () => {
    const variables = themeVariables(PRESETS[0].theme)
    expect(variables["--gc-dark-chart-grid"]).toMatch(/^rgb\(\d+, \d+, \d+\)$/)
    expect(variables["--gc-light-notebook-paper"]).toMatch(/^#[0-9a-f]{6}$/)
  })
})
