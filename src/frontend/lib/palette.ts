// The active theme's name, and its role colors for code that paints them itself (canvas fills, exports).

/** The dark theme's paper, for the browser's and phone's own bars, which read no CSS variable. */
export const DARK_PAPER_HEX = "#030201"

const NEUTRALS = {
  dark:  { foreground: "rgb(230, 230, 230)", background: "rgb(18, 18, 18)" },
  light: { foreground: "rgb(30, 30, 30)", background: "rgb(245, 245, 245)" },
}

export type ThemeName = keyof typeof NEUTRALS
type ColorToken = "ink" | "paper" | "surfaceElevated"

const CSS_VAR: Record<ColorToken, string> = {
  ink:             "--ink",
  paper:           "--paper",
  surfaceElevated: "--surface-elevated",
}

export function activeThemeName(): ThemeName {
  if (typeof document === "undefined") return "dark"
  return document.documentElement.classList.contains("light") ? "light" : "dark"
}

/** The role's color in the active theme; a neutral one where no stylesheet applies. */
export function readToken(name: ColorToken): string {
  const neutrals = NEUTRALS[activeThemeName()]
  const fallback = name === "ink" ? neutrals.foreground : neutrals.background
  if (typeof document === "undefined") return fallback
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(CSS_VAR[name])
    .trim()
  return v || fallback
}
