// Shows the user's stored theme before the first paint, as an inline script of the page.
import type { UserSettingsData } from "@/lib/client"

export const USER_SETTINGS_CACHE_KEY = "user-settings"
export const CUSTOM_THEME_CACHE_KEY = "custom-theme-variables"
/** Keys of a browser that has not cached its user settings yet. */
export const LEGACY_THEME_KEYS = { theme: "theme", glass: "glass" } as const

const STARTUP_KEYS = { settings: USER_SETTINGS_CACHE_KEY, customTheme: CUSTOM_THEME_CACHE_KEY, legacy: LEGACY_THEME_KEYS }

/** A custom theme as CSS variables, in the shape stored under `CUSTOM_THEME_CACHE_KEY`. */
export interface DerivedTheme {
  variables: Record<string, string>
  /** Whether the theme has an accent color. */
  accent: boolean
}

// The source of the next two functions runs inline in the page: they may use only their parameters and browser globals

/** Shows `theme` on `root` in place of the one before, null the app's own look. */
export function showDerivedTheme(root: HTMLElement, theme: DerivedTheme | null) {
  const variables = theme?.variables ?? {}
  for (const name of Array.from(root.style)) if (name.startsWith("--gc-") && !(name in variables)) root.style.removeProperty(name)
  for (const [name, value] of Object.entries(variables)) root.style.setProperty(name, value)
  root.toggleAttribute("data-custom-theme", theme !== null)
  root.toggleAttribute("data-accent", theme?.accent ?? false)
}

function showStoredTheme(keys: typeof STARTUP_KEYS, showCustomTheme: typeof showDerivedTheme) {
  const root = document.documentElement
  try {
    const settings = JSON.parse(localStorage.getItem(keys.settings) ?? "null") as UserSettingsData | null
    const isLight = (settings ? settings.theme : localStorage.getItem(keys.legacy.theme)) === "light"
    const isGlass = settings ? settings.glass === true : localStorage.getItem(keys.legacy.glass) === "on"
    root.classList.toggle("light", isLight)
    root.classList.toggle("glass", isGlass)
    if (settings?.custom_theme) showCustomTheme(root, JSON.parse(localStorage.getItem(keys.customTheme) ?? "null") as DerivedTheme | null)
  } catch {
    root.classList.remove("light")
  }
}

/** The inline script that shows the stored theme; dark without glass where none is stored. */
export function startupThemeScript(): string {
  return `(${showStoredTheme})(${JSON.stringify(STARTUP_KEYS)}, ${showDerivedTheme})`
}
