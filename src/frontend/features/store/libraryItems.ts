// Details of agents, skills and connectors, and the installs, updates and removals under way.
// Both outlive the view: an install takes up to 90 s, and an item opened again still shows it and offers no second one.
import { useSyncExternalStore } from "react"
import {
  agentsResource, fetchStoreItem, installConnectorAt, installStoreItem, refresh, removeStoreItem, resourceFamily,
  type StoreItem, type StoreItemDetail, type StoreItemIdentity,
} from "@/lib/client"
import { createStore } from "@/lib/store"
import { describeError } from "@/lib/utils"

export type LibraryAction = "install" | "update" | "remove"

export interface LibraryActionState {
  running: LibraryAction | null
  error: string | null
}

const IDLE: LibraryActionState = { running: null, error: null }
const actionStates = createStore<ReadonlyMap<string, LibraryActionState>>(new Map())

export function libraryItemId({ kind, catalogue, entry }: StoreItemIdentity): string {
  return JSON.stringify({ kind, catalogue, entry })
}

export const libraryItemResource = resourceFamily((id, signal) => fetchStoreItem(JSON.parse(id) as StoreItemIdentity, signal))

// Also after a skill or connector changes: that can settle an agent's issue
export function renewComposerAgents(): void {
  void refresh(agentsResource)
}

export function useLibraryAction(id: string): LibraryActionState {
  const readState = () => actionStates.get().get(id) ?? IDLE
  return useSyncExternalStore(actionStates.subscribe, readState, readState)
}

function setActionState(id: string, state: LibraryActionState): void {
  actionStates.set(new Map(actionStates.get()).set(id, state))
}

async function remove(item: StoreItem): Promise<void> {
  if (item.installedId === null) throw new Error(`${item.name} is not installed`)
  await removeStoreItem(item.installedId)
  const detail = libraryItemResource(libraryItemId(item))
  const removed = detail.get()
  if (removed) detail.set({ ...removed, state: "available", installedId: null, logins: [] })
}

function keepDetail(installed: StoreItemDetail): void {
  libraryItemResource(libraryItemId(installed)).set(installed)
}

/** Does nothing while an action on `item` is under way. A failure is kept in its action state, not thrown. */
export async function runLibraryAction(item: StoreItem, action: LibraryAction, onChanged: () => void): Promise<void> {
  const id = libraryItemId(item)
  if (actionStates.get().get(id)?.running) return
  setActionState(id, { running: action, error: null })
  try {
    if (action === "remove") await remove(item)
    else keepDetail(await installStoreItem(item))
  } catch (cause) {
    setActionState(id, { running: null, error: describeError(cause) })
    return
  }
  setActionState(id, IDLE)
  renewComposerAgents()
  onChanged()
}

export async function addConnector(url: string, name: string | undefined): Promise<void> {
  keepDetail(await installConnectorAt(url, name))
  renewComposerAgents()
}
