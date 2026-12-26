/**
 * Turns CSS colors, the active theme's role colors (`palette.css`) among them, into `rgb()`/`rgba()` for consumers that parse
 * no `oklch()` or `var()`: the diagrams (`MermaidDiagram.tsx`, `MarkmapDiagram.tsx`), the app's terminals and its
 * ambient ocean (`AmbientBackdrop.tsx`).
 *
 * - A canvas does the conversion, so without one (jsdom) there is no color
 * - A role color is read from `<html>` at the call: it is the theme's that is active then
 */

/** Channels from 0 to 255. */
export type Rgba = [red: number, green: number, blue: number, alpha: number]

const OPAQUE_ALPHA = 255

/** `color` resolved to RGBA, null when it is invisible or no canvas can read it. */
export function toRgba(color: string): Rgba | null {
  const context = document.createElement("canvas").getContext("2d", { willReadFrequently: true })
  if (!context) return null
  // An unparseable color leaves the fill style as it is, so it reads as invisible
  context.fillStyle = "transparent"
  context.fillStyle = color
  context.fillRect(0, 0, 1, 1)
  const [red, green, blue, alpha] = context.getImageData(0, 0, 1, 1).data
  return alpha === 0 ? null : [red, green, blue, alpha]
}

/** The role color `token` (e.g. `--ink`) of the active theme, undefined where no stylesheet or canvas resolves it. */
export function roleColor(token: string): string | undefined {
  const value = getComputedStyle(document.documentElement).getPropertyValue(token).trim()
  const rgba = value ? toRgba(value) : null
  if (!rgba) return undefined
  const [red, green, blue, alpha] = rgba
  if (alpha === OPAQUE_ALPHA) return `rgb(${red}, ${green}, ${blue})`
  return `rgba(${red}, ${green}, ${blue}, ${(alpha / OPAQUE_ALPHA).toFixed(3)})`
}

/** Gives a role's color, like `roleColor`. */
export type RoleColor = (token: string) => string | undefined

/** `roleColor` of the light theme on white paper, whatever theme is active. */
export const paperColor: RoleColor = (token) => token === "--paper" ? "rgb(255, 255, 255)" : roleColor(token.replace(/^--/, "--gc-light-"))
