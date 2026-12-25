// The changes to existing documents: delete, rename and move. Each sends the request, announces the removed, moved or
// rewritten files and reads the affected lists again, so a caller cannot forget a step.
// - Consumes the bare requests of `api/documents.ts`, `fileEvents.ts` and the lists of `resources.ts`
// - A refused request rejects and announces nothing
// - Files are announced as soon as the backend answers, before any list is read: until then an open editor saves to the old path
import * as requests from "../api/documents"
import { announceFileChange, announceFileMove, announceFileRemoval } from "./fileEvents"
import { refresh } from "./resource"
import { projectsResource, refreshProjectDocuments } from "./resources"

/** Delete `path` from project `scope` (the loose notes for ""). */
export async function deleteDocument(scope: string, path: string): Promise<void> {
  for (const removed of await requests.removeDocument(scope, path)) announceFileRemoval(removed)
  await refreshProjectDocuments(scope)
}

/** Rename `path` of project `scope` (a note when empty) and resolve with the renamed document. */
export async function renameDocument(scope: string, path: string, name: string): Promise<requests.RenamedDocument> {
  const renamed = await requests.renameDocument(scope, path, name)
  if (renamed.path !== path) {
    announceFileMove({ from: path, to: renamed.path })
    for (const changed of renamed.changed) announceFileChange(changed)
  }
  // The projects hold the names they give their files.
  await Promise.all([refresh(projectsResource), refreshProjectDocuments(scope)])
  return renamed
}

/** Move `path` from project `fromScope` into project `toScope`, "" being the loose notes. */
export async function moveDocument(path: string, fromScope: string, toScope: string): Promise<void> {
  const moved = await requests.moveDocument(path, fromScope, toScope)
  announceFileMove({ from: path, to: moved.path })
  await Promise.all([refreshProjectDocuments(fromScope), refreshProjectDocuments(toScope)])
}

/** Move the stored project file `path` into the mounted `folder`, where it behaves as a mounted file. */
export async function moveDocumentToFolder(path: string, folder: string): Promise<void> {
  const moved = await requests.moveDocumentToFolder(path, folder)
  announceFileMove({ from: path, to: moved.path })
  // The stored key `project/<slug>/document/…` names the project that listed it.
  await refreshProjectDocuments(path.split("/")[1])
}
