// The items of the tabs Agents, Skills and Connectors beyond one view: their details, and the installs, updates and removals under way.
// - Both outlive the view: an install takes up to a minute and a half, and an item opened again meanwhile still shows it and
//   offers no second one
// - Every success also renews the agents the composer offers: a skill or connector can settle an agent's issue too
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
  /** Why the latest action failed, until the next one starts. */
  error: string | null
}

const IDLE: LibraryActionState = { running: null, error: null }
const actionStates = createStore<ReadonlyMap<string, LibraryActionState>>(new Map())

/** An item's identity as one string, from which its detail is read. */
export function libraryItemId({ kind, catalogue, entry }: StoreItemIdentity): string {
  return JSON.stringify({ kind, catalogue, entry })
}

/** Details by `libraryItemId`. */
export const libraryItemResource = resourceFamily((id, signal) => fetchStoreItem(JSON.parse(id) as StoreItemIdentity, signal))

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

/** Run `action` on `item` unless one is under way, then call `onChanged`. A failure is kept in the item's action state. */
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

/** Install the MCP server at `url`; rejects with the refusal to show. */
export async function addConnector(url: string, name: string | undefined): Promise<void> {
  keepDetail(await installConnectorAt(url, name))
  renewComposerAgents()
}
