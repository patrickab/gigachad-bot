// Colors and fonts of the app's terminals, from the theme of the page around them.
import { toRgba } from "@gigachad/chat-ui/themeColors"
import { activeThemeName, readToken } from "@/lib/palette"

export const TERMINAL_FONT_SIZE = 13
// Local Nerd Fonts first, so icons from the user's config render as in a terminal. "Mono" keeps icons one cell wide.
export const NERD_FONTS = "'JetBrainsMono Nerd Font Mono', 'Symbols Nerd Font Mono'"

type Rgb = [red: number, green: number, blue: number]

/** `color` as opaque RGB, which is all xterm takes. Null when it is invisible. */
function toRgb(color: string): Rgb | null {
  const rgba = toRgba(color)
  if (!rgba) return null
  const [red, green, blue] = rgba
  return [red, green, blue]
}

const rgbCss = ([red, green, blue]: Rgb) => `rgb(${red}, ${green}, ${blue})`

/** Share of ink in the cursor block over the background: clearly visible, softer than full ink. */
const CURSOR_INK_SHARE = 0.3

const mix = (base: Rgb, over: Rgb, share: number): Rgb => base.map((channel, index) => Math.round(channel + (over[index] - channel) * share)) as Rgb

/** Contrast of programs' own colors on a middle surface: they are chosen for a nearly black or white background. */
const MIDDLE_SURFACE_CONTRAST = 3
/** Brightness (0-255) of a middle surface, as custom themes have; the app's own lie outside. */
const MIDDLE_SURFACE = { from: 40, to: 235 }

/** Terminal colors for the background `element` sits on, with the app's ink unless `inkOverride` is given. */
export function terminalTheme(element: HTMLElement, inkOverride?: Rgb) {
  let background: Rgb | null = null
  for (let node: HTMLElement | null = element; node && !background; node = node.parentElement) background = toRgb(getComputedStyle(node).backgroundColor)
  background ??= toRgb(readToken("paper")) ?? [0, 0, 0]
  const ink = inkOverride ?? toRgb(readToken("ink")) ?? [255, 255, 255]
  const [red, green, blue] = background
  const brightness = 0.299 * red + 0.587 * green + 0.114 * blue
  return {
    // The character under the cursor block keeps the ink
    theme: { background: rgbCss(background), foreground: rgbCss(ink), cursor: rgbCss(mix(background, ink, CURSOR_INK_SHARE)), cursorAccent: rgbCss(ink) },
    isLight: brightness > 128,
    /** For xterm's `minimumContrastRatio`; 1 leaves every color as it is. */
    minimumContrast: brightness > MIDDLE_SURFACE.from && brightness < MIDDLE_SURFACE.to ? MIDDLE_SURFACE_CONTRAST : 1,
  }
}

/** xterm's default foreground, the shell's ink on its black background in light mode, where the app ink is dark. */
const SHELL_LIGHT_MODE_INK: Rgb = [229, 229, 229]

/** Colors for a shell, whose panel is black in light mode too. */
export function shellTheme(element: HTMLElement) {
  return terminalTheme(element, activeThemeName() === "light" ? SHELL_LIGHT_MODE_INK : undefined).theme
}
