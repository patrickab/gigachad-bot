/**
 * The active theme's name, and its role colors for code that paints them itself (canvas fills, exports).
 *
 * - The values live in `packages/chat-ui/src/palette.css`, mapped onto the role tokens by `app/globals.css`
 * - Where no stylesheet applies, `readToken` answers a neutral foreground or background, not the palette's color
 */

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

/** The role color as the active stylesheet declares it, else the theme's neutral. */
export function readToken(name: ColorToken): string {
  const neutrals = NEUTRALS[activeThemeName()]
  const fallback = name === "ink" ? neutrals.foreground : neutrals.background
  if (typeof document === "undefined") return fallback
  const v = getComputedStyle(document.documentElement)
    .getPropertyValue(CSS_VAR[name])
    .trim()
  return v || fallback
}
