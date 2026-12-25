// Completes a place's Pi extras: turns what place and role files write into what the Pi engine takes. The one home of
// this step.
// - Consumes: a place merged by `merge.ts`, its provenance naming the layer that listed each extension; the user's Pi
//   agent dir (`piAgentDir()`), read anew at every call
// - Provides: `completedDefinition` for `runRole`'s place path (`resolveRoleInPlaces`) and for callers of
//   `resolvePlace` (genai-host), whose own `definition` keeps the extras as written; `copiedAgentDirFiles` for a caller
//   whose version covers the copied files
// - Keyed by the extras' field names, not by harness; extras that are no mapping pass unchanged
// - A listed path missing from the agent dir is skipped; any other read failure rejects `invalid_input`
import { readdir, readFile, stat } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

import { EngineError, type AgentDefinition, type Json } from "../contract";
import { isPlainObject } from "../values";
import { expandHome } from "./expandHome";
import { piAgentDir } from "./piAgentDir";
import type { ProvenanceEntry, ResolvedPlace } from "./types";

const EXTENSIONS_FIELD = "extras.extensions";

/** `place`'s definition as the engine takes it: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`. */
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition> {
  const { extras } = place.definition;
  if (!isPlainObject(extras)) return place.definition;
  const { agentDirCopies, ...completedExtras } = extras;
  if (Array.isArray(extras.extensions)) {
    completedExtras.extensions = extras.extensions.map((extension) => absoluteExtension(extension, place.provenance));
  }
  if (Array.isArray(agentDirCopies)) completedExtras.agentDirFiles = await copiedAgentDirFiles(extras);
  return { ...place.definition, extras: completedExtras };
}

/** The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir. */
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>> {
  const agentDirectory = piAgentDir();
  const files: Record<string, string> = {};
  for (const copy of agentDirCopiesOf(extras)) {
    try {
      for (const filePath of await listedFiles(join(agentDirectory, copy))) {
        const key = relative(agentDirectory, filePath).split(sep).join("/");
        files[key] = await readFile(filePath, "utf8");
      }
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      throw new EngineError("invalid_input", `agentDirCopies entry ${copy} cannot be copied from ${agentDirectory}: ${reason}`);
    }
  }
  return files;
}

/** The place file reader has checked that each entry is a relative path inside the agent dir. */
function agentDirCopiesOf(extras: Json | undefined): readonly string[] {
  const hasCopies = isPlainObject(extras) && Array.isArray(extras.agentDirCopies);
  return hasCopies ? (extras.agentDirCopies as string[]) : [];
}

/** `extension` absolute, a relative path against the folder of the layer that listed it; no string: as it is. */
function absoluteExtension(extension: Json, provenance: readonly ProvenanceEntry[]): Json {
  if (typeof extension !== "string") return extension;
  const path = expandHome(extension);
  if (isAbsolute(path)) return path;
  const listedBy = provenance.find((entry) => entry.field === EXTENSIONS_FIELD && entry.item === path && !entry.hiddenBy);
  const layerPath = listedBy && "path" in listedBy.from ? listedBy.from.path : undefined;
  if (layerPath === undefined) throw new EngineError("invalid_input", `extension ${extension} is relative, but no place file listed it`);
  return resolve(dirname(layerPath), path);
}

/** The files at `path`: itself when a file (a symlink there followed), every regular file below it when a directory. */
async function listedFiles(path: string): Promise<string[]> {
  const status = await stat(path).catch((error: NodeJS.ErrnoException) => {
    if (error.code === "ENOENT") return undefined;
    throw error;
  });
  if (status === undefined) return [];
  if (status.isFile()) return [path];
  if (status.isDirectory()) return regularFilesBelow(path);
  throw new Error(`${path} is neither a file nor a directory`);
}

/** Every regular file below `directory`, recursively; symlinks inside it are not followed. */
async function regularFilesBelow(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const nested = await Promise.all(
    entries.map(async (entry) => {
      const path = join(directory, entry.name);
      if (entry.isDirectory()) return regularFilesBelow(path);
      return entry.isFile() ? [path] : [];
    }),
  );
  return nested.flat();
}
