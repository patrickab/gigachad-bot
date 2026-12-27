// Per-device settings: the one registry of settings that belong to this browser (layout, open folders), kept in `localStorage`.
// - Provides `DEVICE_SETTINGS` and `useDeviceSetting`; consumes `useStoredString`, so every reader in this tab and other tabs stays in sync
// - Typed entries are read through `useDeviceSetting`; `ownedBy` entries name the key of a reader that parses it itself
// - Settings that follow the user to every device live in `userSettings.ts`, not here
"use client"

import { useCallback } from "react"
import { useStoredString, writeStoredString } from "@/hooks/useStoredString"
import { readStorage } from "@/lib/storage"
import { SERVER_ORIGIN_STORAGE_KEY, ZOOM_STORAGE_KEY } from "@/lib/platform/desktop"

/** A setting read through `useDeviceSetting`: stored as a string under `key`, `fallback` while unset or unreadable. */
export interface DeviceSetting<T> {
  key: string
  fallback: T
  parse: (raw: string) => T | undefined
  /** The stored string; null removes the key, so the fallback applies again. */
  format: (value: T) => string | null
}

/** A setting whose reader parses the stored value itself; listed here so every device key has one place. */
interface OwnedDeviceSetting {
  key: string
}

const flag = (key: string, fallback: boolean): DeviceSetting<boolean> => ({
  key,
  fallback,
  // "1" is how the phone offer stored its dismissal
  parse: (raw) => raw === "true" || raw === "1" ? true : raw === "false" ? false : undefined,
  format: String,
})

const pixels = (key: string, fallback: number): DeviceSetting<number> => ({
  key,
  fallback,
  parse: (raw) => { const value = Number(raw); return Number.isFinite(value) && value > 0 ? value : undefined },
  format: (value) => String(Math.round(value)),
})

const optionalPixels = (key: string): DeviceSetting<number | null> => ({
  key,
  fallback: null,
  parse: (raw) => { const value = Number(raw); return Number.isFinite(value) && value > 0 ? value : undefined },
  format: (value) => value === null ? null : String(Math.round(value)),
})

const share = (key: string, fallback: number): DeviceSetting<number> => ({
  key,
  fallback,
  parse: (raw) => { const value = Number(raw); return Number.isFinite(value) && value > 0 && value < 1 ? value : undefined },
  format: (value) => value.toFixed(3),
})

const choice = <T extends string>(key: string, options: readonly T[], fallback: T): DeviceSetting<T> => ({
  key,
  fallback,
  parse: (raw) => options.find((option) => option === raw),
  format: (value) => value,
})

const ownedBy = (key: string): OwnedDeviceSetting => ({ key })

export const DEVICE_SETTINGS = {
  // Layout
  sidebarCollapsed: flag("sidebar-collapsed", true),
  sidebarWidth: pixels("sidebar-width", 280),
  /** The file panel's share of the width it splits with the chat; a share, so it fits any window. */
  filePanelShare: share("file-panel-share", 0.5),
  ocrSidebarWidth: pixels("ocr-sidebar-width", 340),
  workbenchView: choice("workbench_view", ["split", "editor", "render"] as const, "split"),
  /** The pane a workbench shows in a window or docked, where it has no split. */
  workbenchFramedView: choice("workbench_framed_view", ["render", "editor"] as const, "render"),
  /** The page width of the workbench's single views; null is the split's default. */
  workbenchPageWidth: optionalPixels("workbench_page_width"),
  chatColumnWidth: ownedBy("chat-column-width"),
  factoryColumnGap: ownedBy("gigachad:factory-column-gap"),
  /** Desktop app only: the page zoom (the web app leaves zoom to the browser); the server address is a legacy key, read once for migration. */
  desktopZoom: ownedBy(ZOOM_STORAGE_KEY),
  desktopServerOrigin: ownedBy(SERVER_ORIGIN_STORAGE_KEY),

  // Open folders and sections
  workspaceTree: ownedBy("expanded_workspace_projects"),
  /** Folders on disk opened in the sidebar's workspace tree, by absolute path. */
  diskFolders: ownedBy("expanded_disk_folders"),
  architectureTree: ownedBy("expanded_architecture_tree"),
  /** The wiki's open folders, one key per docs folder. */
  wikiTree: (folder: string) => ownedBy(`expanded_wiki:${folder}`),
  factoryPlanGroups: ownedBy("factory-plans-groups"),
  /** Whose work the factory overview lists: this session's or every session's. */
  factoryPlanScope: choice("factory-plans-scope", ["local", "global"] as const, "local"),
  findingsScope: choice("findings-scope", ["local", "global"] as const, "local"),
  /** How the factory overview shows the plans, once the factory answers their graph. */
  factoryPlanView: choice("factory-plans-view", ["tree", "graph"] as const, "graph"),
  providerUsageOpen: flag("provider_usage_open", false),

  // Other
  phoneOfferDismissed: flag("phone-offer-dismissed", false),
} as const

function parsed<T>(setting: DeviceSetting<T>, raw: string | null): T {
  const value = raw === null ? undefined : setting.parse(raw)
  return value === undefined ? setting.fallback : value
}

/** One device setting's value now, for event handlers that must not act on a rendered value that went stale. */
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T {
  return parsed(setting, readStorage(setting.key))
}

/** Set one device setting from outside a component. */
export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T) {
  writeStoredString(setting.key, setting.format(value))
}

/** One device setting's value and its setter, in sync across components and tabs. */
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void] {
  const [raw, store] = useStoredString(setting.key)
  const set = useCallback((value: T) => store(setting.format(value)), [store, setting])
  return [parsed(setting, raw), set]
}
