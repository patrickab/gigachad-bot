/** The public entry of repo-map: read, write and render a repository's map. */
export { confirmOverview, writeOverview } from "./pages/page.ts";
export { readNote, noteStates, readHeaders } from "./notes/read.ts";
export { writeNote, writeNotes, confirmNotes } from "./notes/write.ts";
export { readDirectories, readRepository, type DirectoriesRead } from "./notes/snapshot.ts";
export {
  NOTE_WRITER_GUIDANCE,
  OVERVIEW_WRITER_GUIDANCE,
  NOTE_READER_GUIDANCE,
  readWriterInstructions,
} from "./notes/guidance.ts";
export { directoryMapViewOf, readRepositoryIndex, readMapViews, repositoryIndexOf, subtreeIndexOf } from "./views/views.ts";
export { renderRepositoryIndex, renderMapViews, renderOverview, renderFileUsages } from "./views/render.ts";
export { directoriesWithId, folderIdsOf } from "./folder-ids.ts";
export { resolveMapAddresses, type MapAddress } from "./map-addresses.ts";
export { readFileUsages, type ExportUsage, type FileUsage } from "./usage.ts";
export type {
  DirectoryFull,
  DirectoryMapView,
  DirectoryState,
  FileMapView,
  MapDetail,
  MapViewEntry,
  MapViewRequest,
  RepositoryIndex,
  TestDirectoryFile,
  TestDirectoryView,
  TestFileView,
} from "./views/types.ts";
export { renderMap, type RenderResult } from "./render/render.ts";
export { isRenderedPath } from "./module-map/tree.ts";
export { listRepositories, resolveStore, type KnownRepository, type ResolvedStore } from "./store.ts";
export type {
  DirectoryView,
  FileEntry,
  FileInterface,
  FileNote,
  FileState,
  FileStatus,
  FileView,
  NoteRead,
  NoteText,
  RepositorySnapshot,
} from "./notes/types.ts";
export { repoStoreName, headCommit } from "./git.ts";
export type {
  Author,
  DirectoryPath,
  Overview,
  StaleReason,
  StoreOptions,
  WriteResult,
} from "./types.ts";
