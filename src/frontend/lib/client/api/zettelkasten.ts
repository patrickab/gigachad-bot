// The user's zettelkasten, a folder of notes on the host, through the backend relay `/api/pi/zettelkasten/*`.
import { apiClient, relayedDataOf } from "../http/request"
import type { components } from "../generated/openapi"

/** A note as the list shows it; `name` identifies it and is what `[[name]]` links to. */
export type ZettelkastenEntry = components["schemas"]["ZettelkastenEntry"]
/** A note with its Markdown text. */
export type ZettelkastenNote = components["schemas"]["ZettelkastenNote"]

/** The notes that hold every word of `query`, the last changed first; all of them for an empty one. */
export async function zettelkastenNotes(query: string, signal?: AbortSignal): Promise<ZettelkastenEntry[]> {
  return relayedDataOf(apiClient.GET("/api/pi/zettelkasten/notes", { params: { query: { query } }, signal }))
}

export async function zettelkastenNote(name: string, signal?: AbortSignal): Promise<ZettelkastenNote> {
  return relayedDataOf(apiClient.GET("/api/pi/zettelkasten/note", { params: { query: { name } }, signal }))
}

export async function markZettelkastenNoteRead(name: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/read", { body: { name } }))
}

export async function deleteZettelkastenNote(name: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/delete", { body: { name } }))
}

/** Replace a note's whole file, header included; refused when it no longer is `replaced`, the `source` it was read with. */
export async function editZettelkastenNote(name: string, source: string, replaced: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/edit", { body: { name, source, replaced } }))
}

/** Store the saved plot *plot* as a still image for the notes, resolving to the Markdown that shows it in any of them. */
export async function storeZettelkastenPlot(plot: string): Promise<string> {
  return (await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/plot", { body: { plot } }))).reference
}

/** Move a note into `folder`, "" for unsorted. */
export async function moveZettelkastenNote(name: string, folder: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/move", { body: { name, folder } }))
}

/** The names of all folders, the empty ones too. */
export async function zettelkastenFolders(signal?: AbortSignal): Promise<string[]> {
  return relayedDataOf(apiClient.GET("/api/pi/zettelkasten/folders", { signal }))
}

export async function createZettelkastenFolder(folder: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/folders/create", { body: { folder } }))
}

export async function renameZettelkastenFolder(folder: string, to: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/folders/rename", { body: { folder, to } }))
}

/** Delete an empty folder; one that holds anything is refused. */
export async function deleteZettelkastenFolder(folder: string): Promise<void> {
  await relayedDataOf(apiClient.POST("/api/pi/zettelkasten/folders/delete", { body: { folder } }))
}
