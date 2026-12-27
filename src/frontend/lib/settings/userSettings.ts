// Per-user settings: the one registry of settings that follow the user to every device, stored on the server (`/api/settings`).
// - Consumes `fetchUserSettings`/`updateUserSettings`; provides `useUserSetting`, `setUserSetting`, `loadUserSettings`, `loadUserSettingsAtStart`
// - The server keeps only what the user changed; the defaults live here, in `USER_SETTING_DEFAULTS`
// - A copy is cached in the browser ("user-settings") so the layout's startup script applies theme, custom theme and glass before the first paint
// - A page follows changes made elsewhere: another tab's cache by its `storage` event (adopted without writing it back),
//   another device's by loading when the page becomes visible. A value whose store is unanswered is never replaced
// - Settings that belong to one device (widths, open folders) live in `deviceSettings.ts`, not here
"use client"

import { useSyncExternalStore } from "react"
import { fetchUserSettings, updateUserSettings, type UserSettingsData } from "@/lib/client"
import { applyCustomTheme, rememberCustomTheme, type CustomTheme } from "@/lib/theme/customTheme"
import { readStorage, removeStorage, writeStorage } from "@/lib/storage"

type Stored<K extends keyof UserSettingsData> = NonNullable<UserSettingsData[K]>

/** Every per-user setting with the value it has for the user. */
export interface UserSettings {
  theme: Stored<"theme">
  /** The colors the user chose; null is the app's own look. */
  custom_theme: CustomTheme | null
  glass: boolean
  animated_background: boolean
  /** Edit text documents in Neovim, where the platform and backend offer it. */
  neovim: boolean
  /** The harness and model a new thread starts on; null is Pi on the chat's own model. */
  launch_model: Stored<"launch_model"> | null
  /** The model selector the user most recently picked or chatted with: new chats and Pi threads start on it; null before the first. */
  last_model: string | null
  /** Per proprietary harness, the model ids its pick list keeps; absent offers every model. */
  harness_models: Stored<"harness_models">
  /** The chat tools last enabled and the tools known then; null keeps each tool's default. */
  enabled_tools: Stored<"enabled_tools"> | null
  diff_layout: Stored<"diff_layout">
  plan_tree_view: Stored<"plan_tree_view">
  factory_panel_tab: Stored<"factory_panel_tab">
}

export type UserSettingName = keyof UserSettings

export const USER_SETTING_DEFAULTS: UserSettings = {
  theme: "dark",
  custom_theme: null,
  glass: false,
  animated_background: true,
  neovim: false,
  launch_model: null,
  last_model: null,
  harness_models: {},
  enabled_tools: null,
  diff_layout: "auto",
  plan_tree_view: "figures",
  factory_panel_tab: "plans",
}

/** Browser key of the cached copy; `app/layout.tsx` reads it before hydration. */
export const USER_SETTINGS_CACHE_KEY = "user-settings"

interface State {
  /** What the user changed, as last known: the cache, then the server's answer. */
  stored: UserSettingsData
  /** A value is known: from the cache or the server. */
  ready: boolean
}

let state: State | null = null
/** Settings imported from the browser keys used before settings moved to the server, sent on the first load. */
let legacyImport: UserSettingsData | null = null
/** Names changed while a load is in flight: the load must not overwrite them. */
const changedDuringLoad = new Set<keyof UserSettingsData>()
/** One entry per store the server has not answered yet. */
const unansweredStores: (keyof UserSettingsData)[] = []
let loading: Promise<void> | null = null
let hasLoadedAtStart = false
let isThemeShown = false
const listeners = new Set<() => void>()

const SERVER_STATE: State = { stored: {}, ready: false }

function current(): State {
  if (state) return state
  const cached = parseCache(readStorage(USER_SETTINGS_CACHE_KEY))
  if (cached) {
    state = { stored: cached, ready: true }
  } else {
    legacyImport = readLegacySettings()
    state = { stored: legacyImport, ready: false }
  }
  return state
}

function parseCache(raw: string | null): UserSettingsData | null {
  const parsed = parseJson(raw)
  return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed) ? parsed as UserSettingsData : null
}

function commit(next: State) {
  writeStorage(USER_SETTINGS_CACHE_KEY, JSON.stringify(next.stored))
  show(next)
}

function show(next: State) {
  const previous = state
  state = next
  applyToDocument(previous?.stored, next.stored)
  listeners.forEach((listener) => listener())
}

function effective<K extends UserSettingName>(stored: UserSettingsData, name: K): UserSettings[K] {
  return (stored[name] ?? USER_SETTING_DEFAULTS[name]) as UserSettings[K]
}

/** Theme and glass are classes on `<html>` (globals.css), a custom theme overrides palette variables there; the startup script sets them first from the cache. */
function applyToDocument(previous: UserSettingsData | undefined, next: UserSettingsData) {
  if (typeof document === "undefined") return
  const root = document.documentElement
  if (!previous || effective(previous, "theme") !== effective(next, "theme")) root.classList.toggle("light", effective(next, "theme") === "light")
  if (!previous || effective(previous, "glass") !== effective(next, "glass")) root.classList.toggle("glass", effective(next, "glass"))
  if (JSON.stringify(previous?.custom_theme ?? null) !== JSON.stringify(next.custom_theme ?? null)) showCustomTheme(next)
}

function showCustomTheme(stored: UserSettingsData) {
  const theme = effective(stored, "custom_theme")
  applyCustomTheme(theme)
  rememberCustomTheme(theme)
}

/** `incoming`, except that the named settings keep the value held here. */
function keepingHeld(incoming: UserSettingsData, names: Iterable<keyof UserSettingsData>): UserSettingsData {
  const held = current().stored
  return { ...incoming, ...Object.fromEntries([...names].map((name) => [name, held[name]])) }
}

/** Reads the user's settings from the server, once per call; the first call also uploads settings kept by older versions in this browser. */
export function loadUserSettings(): Promise<void> {
  if (!isThemeShown) {
    // The startup script showed the colors as an earlier version of the app may have derived them
    isThemeShown = true
    showCustomTheme(current().stored)
  }
  loading ??= (async () => {
    changedDuringLoad.clear()
    // The server may answer this load from before it applies these
    unansweredStores.forEach((name) => changedDuringLoad.add(name))
    try {
      let server = await fetchUserSettings()
      const imported = legacyImport && unsetIn(server, legacyImport)
      if (imported) server = await updateUserSettings(imported)
      if (legacyImport) removeLegacySettings()
      legacyImport = null
      commit({ stored: keepingHeld(server, changedDuringLoad), ready: true })
    } finally {
      loading = null
    }
  })()
  return loading
}

/** Loads the settings on the first call of an app start; a failed load leaves the cached ones. */
export function loadUserSettingsAtStart() {
  if (hasLoadedAtStart) return
  hasLoadedAtStart = true
  void loadUserSettings().catch(() => {})
}

/** Changes one setting for the user: shown at once, stored on the server; a failed store reloads the server's value. */
export function setUserSetting<K extends UserSettingName>(name: K, value: UserSettings[K]) {
  const { stored, ready } = current()
  if (loading) changedDuringLoad.add(name)
  commit({ stored: { ...stored, [name]: value }, ready })
  unansweredStores.push(name)
  Promise.resolve()
    .then(() => updateUserSettings({ [name]: value }))
    .finally(() => { unansweredStores.splice(unansweredStores.indexOf(name), 1) })
    .catch(() => {
      // A load in flight must not keep the value that was not stored, unless a newer change replaced it
      if (current().stored[name] === value) changedDuringLoad.delete(name)
      void loadUserSettings().catch(() => {})
    })
}

/** Records `model` as the user's most recently used model (`last_model`); a model already recorded stores nothing. */
export function rememberLastModel(model: string) {
  if (model && effective(current().stored, "last_model") !== model) setUserSetting("last_model", model)
}

/** Forgets the in-memory copy: the next read starts again from the browser's cache. Tests call it between cases. */
export function resetUserSettings() {
  state = null
  legacyImport = null
  loading = null
  hasLoadedAtStart = false
  isThemeShown = false
  changedDuringLoad.clear()
  unansweredStores.length = 0
}

function adoptOtherTabsCache(event: StorageEvent) {
  if (event.key !== USER_SETTINGS_CACHE_KEY) return
  const cached = parseCache(event.newValue)
  if (!cached) return
  if (loading) {
    // The load in flight may answer from before the other tab's change
    const held = current().stored
    const changed = (Object.keys(cached) as (keyof UserSettingsData)[]).filter((name) => JSON.stringify(cached[name]) !== JSON.stringify(held[name]))
    changed.forEach((name) => changedDuringLoad.add(name))
  }
  show({ stored: keepingHeld(cached, unansweredStores), ready: true })
}

function loadWhenVisible() {
  if (document.visibilityState === "visible") void loadUserSettings().catch(() => {})
}

function subscribe(listener: () => void) {
  listeners.add(listener)
  // Adding the same function again is a no-op, so these never stack up
  window.addEventListener("storage", adoptOtherTabsCache)
  document.addEventListener("visibilitychange", loadWhenVisible)
  return () => { listeners.delete(listener) }
}

/** One setting's value for the user and its setter; re-renders when it changes. */
export function useUserSetting<K extends UserSettingName>(name: K): [UserSettings[K], (value: UserSettings[K]) => void] {
  const value = useSyncExternalStore(subscribe, () => effective(current().stored, name), () => USER_SETTING_DEFAULTS[name])
  return [value, (next) => setUserSetting(name, next)]
}

/** A value is known, from this browser's cache or the server; false only on a browser's first visit until the load answers. */
export function useUserSettingsReady(): boolean {
  return useSyncExternalStore(subscribe, () => current().ready, () => SERVER_STATE.ready)
}

function unsetIn(server: UserSettingsData, local: UserSettingsData): UserSettingsData | null {
  const missing = Object.fromEntries(Object.entries(local).filter(([name]) => server[name as keyof UserSettingsData] == null))
  return Object.keys(missing).length > 0 ? missing : null
}

// Browser keys of settings that older versions kept per device. Read once on a browser without the cache, then removed.
const LEGACY_KEYS = {
  theme: "theme",
  glass: "glass",
  neovim: "neovim",
  launch_model: "launch-harness",
  enabled_tools: "gigachad-enabled-tools",
  diff_layout: "diff-layout",
  plan_tree_view: "gigachad.planTree.view",
  factory_panel_tab: "factory-panel-tab",
} as const
const LEGACY_HARNESS_MODELS_PREFIX = "harness-models:"

function legacyKeys(): string[] {
  try {
    return Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index) ?? "")
  } catch {
    return []
  }
}

function parseJson(raw: string | null): unknown {
  try {
    return JSON.parse(raw ?? "null")
  } catch {
    return null
  }
}

const isStrings = (value: unknown): value is string[] => Array.isArray(value) && value.every((item) => typeof item === "string")

function readLegacySettings(): UserSettingsData {
  if (typeof window === "undefined") return {}
  const read = (name: keyof typeof LEGACY_KEYS) => readStorage(LEGACY_KEYS[name])
  const settings: UserSettingsData = {}
  const theme = read("theme")
  if (theme === "light" || theme === "dark") settings.theme = theme
  const glass = read("glass")
  if (glass === "on" || glass === "off") settings.glass = glass === "on"
  const neovim = read("neovim")
  if (neovim === "true" || neovim === "false") settings.neovim = neovim === "true"
  const launch = parseJson(read("launch_model")) as Record<string, unknown> | null
  if (launch && typeof launch.harness === "string" && typeof launch.model === "string") {
    settings.launch_model = { harness: launch.harness, model: launch.model, thinking: typeof launch.thinking === "string" ? launch.thinking : null }
  }
  const tools = parseJson(read("enabled_tools")) as Record<string, unknown> | null
  if (isStrings(tools)) settings.enabled_tools = { enabled: tools, known: tools }
  else if (tools && isStrings(tools.enabled) && isStrings(tools.known)) settings.enabled_tools = { enabled: tools.enabled, known: tools.known }
  const diff = read("diff_layout")
  if (diff === "unified" || diff === "split" || diff === "auto") settings.diff_layout = diff
  const view = read("plan_tree_view")
  if (view === "figures" || view === "timeline") settings.plan_tree_view = view
  const tab = read("factory_panel_tab")
  if (tab === "plans" || tab === "analytics" || tab === "docs") settings.factory_panel_tab = tab
  const harnessModels = Object.fromEntries(legacyKeys()
    .filter((key) => key.startsWith(LEGACY_HARNESS_MODELS_PREFIX))
    .map((key) => [key.slice(LEGACY_HARNESS_MODELS_PREFIX.length), parseJson(readStorage(key))] as const)
    .filter((entry): entry is readonly [string, string[]] => isStrings(entry[1])))
  if (Object.keys(harnessModels).length > 0) settings.harness_models = harnessModels
  return settings
}

function removeLegacySettings() {
  Object.values(LEGACY_KEYS).forEach(removeStorage)
  legacyKeys().filter((key) => key.startsWith(LEGACY_HARNESS_MODELS_PREFIX)).forEach(removeStorage)
}
