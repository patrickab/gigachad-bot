import { useContext, useEffect, useSyncExternalStore } from "react"
import { TabContext } from "@/contexts/TabContext"

const directories = new Map<string, string>()
const listeners = new Set<() => void>()

function setDirectory(tabId: string, directory: string | null): void {
  if (directory === null) directories.delete(tabId)
  else directories.set(tabId, directory)
  listeners.forEach((listener) => listener())
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/** The working directory of tab `tabId`: the folder of the project its surface shows, undefined when it shows none. Read when needed. */
export function tabWorkingDirectory(tabId: string): string | undefined {
  return directories.get(tabId)
}

/** The working directory of tab `tabId` for rendering: re-renders when it changes, undefined without a tab or a claim. */
export function useWorkingDirectory(tabId: string | null): string | undefined {
  const read = () => (tabId === null ? undefined : directories.get(tabId))
  return useSyncExternalStore(subscribe, read, read)
}

/**
 * Make `directory` the enclosing tab's working directory while the calling surface is mounted (the Pi session's cwd, a factory task's worktree, a workbench file's folder).
 *
 * - Null or empty claims nothing. Outside a tab it does nothing
 */
export function useTabWorkingDirectory(directory: string | null | undefined): void {
  // eslint-disable-next-line no-restricted-syntax -- chrome-blind on purpose: only a tab claims a working directory, never the app's chrome
  const tabId = useContext(TabContext)?.tab.id
  useEffect(() => {
    if (!tabId || !directory) return
    setDirectory(tabId, directory)
    return () => {
      if (directories.get(tabId) === directory) setDirectory(tabId, null)
    }
  }, [tabId, directory])
}
