import { expect, test } from "bun:test";
import * as entry from "./index.ts";
import type {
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
  KnownRepository,
  RepositorySnapshot,
  ResolvedStore,
} from "./index.ts";

/** Compile-time check: every contract type is importable from the entry. */
export type ContractTypes = [
  ContentHash, DirectoryView, FileEntry, FileNote, FileState, FileStatus, FileView, NoteRead,
  NoteText, NoteVersion, NoteWrite, NotesConfirm, NotesReadOptions, RepositorySnapshot, ResolvedStore, KnownRepository,
];

const CONTRACT_FUNCTIONS = [
  "readNote", "noteStates", "readNoteVersions", "writeNote", "confirmNotes",
  "renderNote", "readRepository", "resolveStore", "readPage", "writeOverview", "readModuleMap",
  "readWriterInstructions", "readWriterGuidance", "listRepositories",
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
