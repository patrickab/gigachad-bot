// Builders of a tab and its tab context for tests: an empty chat tab, in front, whose actions do nothing.
import { DEFAULT_TAB_CONFIG } from "@/contexts/SettingsContext"
import type { Tab, TabContextValue } from "@/contexts/TabContext"

export function fakeTab(overrides: Partial<Tab> = {}): Tab {
  return {
    id: "tab-1", chatId: "c1", historyFile: null, title: null, config: DEFAULT_TAB_CONFIG,
    projectSlug: null, chatProjectSlug: null, workspaceItem: null, itemHidden: false, ...overrides,
  }
}

const noop = () => {}

export function fakeTabContext(tab: Partial<Tab> = {}, overrides: Partial<TabContextValue> = {}): TabContextValue {
  return {
    tab: fakeTab(tab),
    isActive: true,
    updateConfig: noop, hideItem: noop, dropItem: noop, setWorkspaceItem: noop, setHistoryFile: noop, setTitle: noop,
    ...overrides,
  }
}
