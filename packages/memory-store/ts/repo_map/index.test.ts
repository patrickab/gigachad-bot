import { expect, test } from "bun:test";
import * as entry from "./index.ts";
import type {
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
  NotesConfirm,
  NotesReadOptions,
  KnownRepository,
  RepositorySnapshot,
  SnapshotDiagnostics,
  ResolvedStore,
  ChangeRow,
  DirectoryFull,
  DirectoryMapView,
  DirectoryState,
  FileMapView,
  IndexDirectory,
  IndexFile,
  MapDetail,
  MapViewEntry,
  MapViewRequest,
  Overview,
  OverviewParts,
  OverviewPartsWrite,
  OverviewWrite,
  RenderOptions,
  RenderResult,
  RepositoryIndex,
} from "./index.ts";
import {
  isRenderedPath,
  readMapViews,
  readRepository,
  readRepositoryIndex,
  renderMap,
  renderMapViews,
  renderRepositoryIndex,
  RepoMapError,
  writeNote,
  writeOverview,
  NOTE_WRITER_GUIDANCE,
  OVERVIEW_WRITER_GUIDANCE,
} from "./index.ts";

/** Compile-time check: every contract type is importable from the entry. */
export type ContractTypes = [
  ContentHash, DirectoryView, FileEntry, FileNote, FileState, FileStatus, FileView, NoteRead,
  NoteText, NoteVersion, NoteWrite, NotesConfirm, NotesReadOptions, RepositorySnapshot, ResolvedStore, KnownRepository,
];

const CONTRACT_FUNCTIONS = [
  "readNote", "noteStates", "readNoteVersions", "writeNote", "writeNotes", "confirmNotes",
  "renderNote", "readRepository", "resolveStore", "readPage", "writeOverview", "readModuleMap",
  "readWriterInstructions", "readWriterGuidance", "listRepositories",
  "readRepositoryIndex", "readMapViews", "renderRepositoryIndex", "renderMapViews", "renderMap", "isRenderedPath",
  "affectedTests", "readDirectories", "repositoryIndexOf", "directoryMapViewOf",
];

test("the entry offers every function of the contracts", () => {
  for (const name of CONTRACT_FUNCTIONS) {
    expect(typeof (entry as Record<string, unknown>)[name], name).toBe("function");
  }
});

test("the entry offers both guidance texts", () => {
  expect(entry.NOTE_WRITER_GUIDANCE.length).toBeGreaterThan(0);
  expect(entry.NOTE_READER_GUIDANCE.length).toBeGreaterThan(0);
});

test("the entry offers the overview writer guidance", () => {
  expect(entry.OVERVIEW_WRITER_GUIDANCE.length).toBeGreaterThan(0);
});

/** Compile-time checks of the consumer contracts; never called at run time. */
export type MapViewTypes = [
  MapDetail, MapViewRequest, DirectoryFull, IndexDirectory, IndexFile, RepositoryIndex, DirectoryState,
  OverviewParts, ChangeRow, Overview, OverviewPartsWrite, RenderOptions,
];

export async function checkMapViewsConsumer(): Promise<void> {
  const entries: Promise<MapViewEntry[]> = readMapViews("r", { files: ["a"], detail: "full" }, { store: "s" });
  for (const viewEntry of await entries) {
    if (viewEntry.kind === "file") {
      const fileView: FileMapView = viewEntry;
      const contentHash: ContentHash | null | undefined = fileView.full?.contentHash;
      const fileImportedBy: string[] | undefined = fileView.full?.importedBy;
      void [contentHash, fileImportedBy];
    } else if (viewEntry.kind === "directory") {
      const directoryView: DirectoryMapView = viewEntry;
      const importedBy: string[] | undefined = directoryView.full?.importedBy;
      void importedBy;
    }
  }
  const summary: Overview["parts"]["summary"] = null as string | null;
  const entryLine: FileNote["entry"] = undefined as string | undefined;
  void [summary, entryLine, readRepositoryIndex, renderRepositoryIndex, renderMapViews];
}

export async function checkInterfacesConsumer(): Promise<void> {
  const [fileEntry, directoryEntry] = await readMapViews("r", { files: ["a"], directories: ["d"], detail: "full" }, { store: "s" });
  const fileInterfaces: FileInterface[] | undefined = (fileEntry as FileMapView).interfaces;
  const directoryInterfaces: FileInterface[] | undefined = (directoryEntry as DirectoryMapView).interfaces;
  const snapshot = await readRepository("r", { store: "s" });
  const snapshotInterfaces: FileInterface[] = snapshot.interfaces;
  const diagnostics: SnapshotDiagnostics = snapshot.diagnostics;
  const parseErrorFiles: string[] = diagnostics.parseErrorFiles;
  const row = snapshotInterfaces[0]!;
  const line: number | null = row.line;
  const endLine: number | null = row.endLine;
  const importedBy: string[] = row.importedBy;
  const kind: InterfaceKind = row.kind;
  const isReExport: boolean = kind === "re-export";
  const useCount: number = row.useCount;
  void [fileInterfaces, directoryInterfaces, parseErrorFiles, line, endLine, importedBy, isReExport, useCount];
}

export function checkMapWritesConsumer(): void {
  const overviewWrite: OverviewWrite = {
    store: "s", repositoryDir: "r", directory: "ts", base: null, author: { role: "coder", id: "a" },
    parts: { summary: "s", description: "d", boundaries: ["x"], whereToChange: [{ change: "c", paths: ["ts/a.ts"] }] },
  };
  const textOnlyWrite: OverviewWrite = {
    store: "s", repositoryDir: "r", directory: "ts", base: null, author: { role: "coder", id: "a" }, text: "t",
  };
  const noteWrite: NoteWrite = {
    repositoryDir: "r", path: "ts/a.ts", contentHash: "h" as ContentHash, author: { role: "coder", id: "a" },
    summary: "s", description: "d", consumes: [], provides: [], entry: "Backend app",
  };
  const guidance: string[] = [NOTE_WRITER_GUIDANCE, OVERVIEW_WRITER_GUIDANCE];
  const isInvalidOverview: boolean = (null as unknown as RepoMapError["code"]) === "invalid_overview";
  void [overviewWrite, textOnlyWrite, noteWrite, guidance, isInvalidOverview, writeNote, writeOverview];
}

export async function checkRenderConsumer(): Promise<void> {
  const result: Promise<RenderResult> = renderMap("/repo", { store: "s" });
  const { written, removed, files, outDir } = await result;
  const lists: string[][] = [written, removed, files];
  const isRendered: boolean = isRenderedPath(".docs/map/ts.md");
  void [lists, outDir as string, isRendered];
}
