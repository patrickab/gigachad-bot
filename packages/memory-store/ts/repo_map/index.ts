/** The public entry of repo-map: read, write and render a repository's map, and select the test files a change affects. */
export { confirmOverview, writeOverview } from "./pages/page.ts";
export { readNote, noteStates, readNoteVersions } from "./notes/read.ts";
export { writeNote, writeNotes, confirmNotes } from "./notes/write.ts";
export { renderNote } from "./notes/render.ts";
export { readDirectories, readRepository, type DirectoriesRead } from "./notes/snapshot.ts";
export {
  NOTE_WRITER_GUIDANCE,
  OVERVIEW_WRITER_GUIDANCE,
  NOTE_READER_GUIDANCE,
  readWriterInstructions,
  readWriterGuidance,
} from "./notes/guidance.ts";
export { directoryMapViewOf, readRepositoryIndex, readMapViews, repositoryIndexOf, subtreeIndexOf } from "./views/views.ts";
export { renderRepositoryIndex, renderMapViews, renderOverview } from "./views/render.ts";
export type {
  DirectoryFull,
  DirectoryMapView,
  DirectoryState,
  FileMapView,
  IndexDirectory,
  IndexFile,
  MapDetail,
  MapViewEntry,
  MapViewRequest,
  RepositoryIndex,
  UnknownMapPath,
} from "./views/types.ts";
export { renderMap, type RenderOptions, type RenderResult } from "./render/render.ts";
export { isRenderedPath } from "./module-map/tree.ts";
export { affectedTests, type AffectedTests, type AffectedTestsRequest } from "./affected-tests.ts";
export { listRepositories, resolveStore, type KnownRepository, type ResolvedStore } from "./store.ts";
export type {
  ContentHash,
  DirectoryView,
  FileEntry,
  FileInterface,
  FileNote,
  FileState,
  FileStatus,
  FileView,
  InterfaceKind,
  NoteRead,
  NoteText,
  NoteVersion,
  NoteWrite,
  NoteWriteResult,
  NotesConfirm,
  NotesReadOptions,
  NotesWrite,
  RepositorySnapshot,
  SnapshotDiagnostics,
} from "./notes/types.ts";
export { repoStoreName, headCommit } from "./git.ts";
export {
  RepoMapError,
  type Author,
  type ChangeRow,
  type DirectoryPath,
  type Overview,
  type OverviewConfirm,
  type OverviewParts,
  type OverviewPartsWrite,
  type OverviewVersion,
  type OverviewWrite,
  type PageFile,
  type StaleReason,
  type StoreOptions,
  type WriteResult,
} from "./types.ts";
