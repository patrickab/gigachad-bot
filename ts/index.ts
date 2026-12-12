/** repo-map: directory pages, the module map, file notes (read, write, confirm, render), the repository snapshot, store resolution and the known repositories. */
export { readPage, writeOverview } from "./pages/page.ts";
export { renderPage } from "./pages/render.ts";
export { readModuleMap } from "./module-map/index.ts";
export { readNote, noteStates, readNoteVersions } from "./notes/read.ts";
export { writeNote, confirmNotes } from "./notes/write.ts";
export { renderNote } from "./notes/render.ts";
export { readRepository } from "./notes/snapshot.ts";
export {
  NOTE_WRITER_GUIDANCE,
  NOTE_READER_GUIDANCE,
  readWriterInstructions,
  readWriterGuidance,
} from "./notes/guidance.ts";
export { listRepositories, resolveStore, type KnownRepository, type ResolvedStore } from "./store.ts";
export type {
  ContentHash,
  DirectoryView,
  FileEntry,
  FileNote,
  FileState,
  FileStatus,
  FileView,
  NoteRead,
  NoteText,
  NoteVersion,
  NoteWrite,
  NotesConfirm,
  NotesReadOptions,
  RepositorySnapshot,
} from "./notes/types.ts";
export { repoStoreName, headCommit } from "./git.ts";
export {
  RepoMapError,
  type Author,
  type DirectoryPath,
  type Overview,
  type OverviewVersion,
  type OverviewWrite,
  type Page,
  type PageChild,
  type PageFile,
  type StaleReason,
  type StoreOptions,
  type WriteResult,
} from "./types.ts";
