// The registry of the settings that belong to this browser, such as widths and open folders, and the access to them.
"use client"

import { useCallback } from "react"
import { useStoredString, writeStoredString } from "@/hooks/useStoredString"
import { readStorage } from "@/lib/storage"
import { ZOOM_STORAGE_KEY } from "@/lib/platform/desktop"

/** A setting stored as a string under `key`; `fallback` applies while it is unset or unreadable. */
export interface DeviceSetting<T> {
  key: string
  fallback: T
  parse: (raw: string) => T | undefined
  /** The stored string; null unsets the setting. */
  format: (value: T) => string | null
}

/** A setting whose reader parses the stored value itself. */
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
  /** The left sidebar's width with the list of a mode or the diff's files. */
  sidebarListWidth: pixels("sidebar-list-width", 280),
  /** The left sidebar's width with the chat of the document in the center. */
  sidebarChatWidth: pixels("sidebar-chat-width", 360),
  /** The left sidebar's share of the window with a document or canvas. */
  sidebarContentShare: share("sidebar-content-share", 0.4),
  /** Whether projects list their chats, agents and worktrees; "auto" goes by the editor. */
  sidebarSessions: choice("sidebar-sessions", ["auto", "shown", "hidden"] as const, "auto"),
  /** The file panel's share of the width it splits with the chat. */
  filePanelShare: share("file-panel-share", 0.5),
  ocrSidebarWidth: pixels("ocr-sidebar-width", 340),
  /** The part of the document a workbench shows in a window or docked, where only one fits. */
  workbenchFramedView: choice("workbench_framed_view", ["render", "editor"] as const, "render"),
  /** The document's share of the center it splits with the editor. */
  workbenchSplitShare: share("workbench-split-share", 0.5),
  /** The page width of a workbench's document alone in the center or in a window; null is its default. */
  workbenchPageWidth: optionalPixels("workbench_page_width"),
  chatColumnWidth: ownedBy("chat-column-width"),
  factoryColumnGap: ownedBy("gigachad:factory-column-gap"),
  desktopZoom: ownedBy(ZOOM_STORAGE_KEY),

  // Open folders and sections
  workspaceTree: ownedBy("expanded_workspace_projects"),
  /** Folders on disk opened in the sidebar's workspace tree, by absolute path. */
  diskFolders: ownedBy("expanded_disk_folders"),
  architectureTree: ownedBy("expanded_architecture_tree"),
  wikiTree: (folder: string) => ownedBy(`expanded_wiki:${folder}`),
  /** The inbox groups that are shut. */
  inboxGroups: ownedBy("collapsed-inbox-groups"),
  factoryPlanGroups: ownedBy("factory-plans-groups"),
  /** Whose work the factory overview lists: this session's or every session's. */
  factoryPlanScope: choice("factory-plans-scope", ["local", "global"] as const, "local"),
  findingsScope: choice("findings-scope", ["local", "global"] as const, "local"),
  /** How a plan's page shows its work, once the factory answers its graph. */
  factoryPlanView: choice("factory-plans-view", ["tree", "graph"] as const, "graph"),
  providerUsageOpen: flag("provider_usage_open", false),

  // Diagrams
  /** How drawings on canvases look. */
  drawingLook: choice("gigachad:diagram-look:drawing", ["sketch", "clean"] as const, "sketch"),
  /** How graphs look, such as the architecture's and the factory's. */
  graphLook: choice("gigachad:diagram-look:graph", ["sketch", "clean"] as const, "clean"),

  // Other
  phoneOfferDismissed: flag("phone-offer-dismissed", false),
} as const

function parsed<T>(setting: DeviceSetting<T>, raw: string | null): T {
  const value = raw === null ? undefined : setting.parse(raw)
  return value === undefined ? setting.fallback : value
}

/** The value now, for event handlers whose rendered value may be stale. */
export function readDeviceSetting<T>(setting: DeviceSetting<T>): T {
  return parsed(setting, readStorage(setting.key))
}

export function writeDeviceSetting<T>(setting: DeviceSetting<T>, value: T) {
  writeStoredString(setting.key, setting.format(value))
}

/** The value and its setter, in sync across components and tabs. */
export function useDeviceSetting<T>(setting: DeviceSetting<T>): [T, (value: T) => void] {
  const [raw, store] = useStoredString(setting.key)
  const set = useCallback((value: T) => store(setting.format(value)), [store, setting])
  return [parsed(setting, raw), set]
}
