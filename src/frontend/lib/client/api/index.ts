// The HTTP API of the backend, one module per route family: an `export` in a domain file is public, request helpers live in `http/request.ts`.
// Deleting, renaming and moving a document are public through `state/documentChanges.ts` only, so their bare requests stay out.
export { ApiError, currentConnectionPool, leaveConnectionPool } from "../http/request"
export * from "./models"
export * from "./system"
export * from "./logins"
export * from "./chat"
export * from "./uploads"
export * from "./fileroots"
export * from "./findings"
export * from "./git"
export {
  addDocument, addRootFilesToProject, createDocument, listAllDocuments, listNotes, listProjectDocuments, writeBinaryDocument,
  writeDocument, type RenamedDocument,
} from "./documents"
export * from "./canvases"
export * from "./shareLinks"
export * from "./architecture"
export * from "./projects"
export * from "./plugins"
export * from "./memory"
export * from "./pi"
export * from "./threads"
export * from "./threadWorkspace"
export * from "./workbench"
export * from "./latex"
export * from "./factory"
export * from "./decisions"
export * from "./jupyter"
