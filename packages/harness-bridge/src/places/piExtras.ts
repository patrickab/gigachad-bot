// Turns the Pi extras that place and role files write into what the Pi engine takes: absolute extension paths and the
// content of the files to copy.
import { readdir, readFile, stat } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";

import { EngineError, type AgentDefinition, type Json } from "../contract";
import { isPlainObject } from "../values";
import { expandHome } from "./expandHome";
import { readAgentDirCopies } from "./layerFile";
import { piAgentDir } from "./piAgentDir";
import type { PlaceSource, ResolvedPlace } from "./types";

const EXTENSIONS_FIELD = "extras.extensions";

/** `place`'s definition with its `extensions` absolute and its `agentDirCopies` read into `agentDirFiles`. */
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition> {
  const { extras } = place.definition;
  if (!isPlainObject(extras)) return place.definition;
  const { agentDirCopies, ...completedExtras } = extras;
  if (Array.isArray(extras.extensions)) {
    const listedBy = extensionSources(place.provenance);
    completedExtras.extensions = extras.extensions.map((extension, index) => absoluteExtension(extension, listedBy[index]));
  }
  if (Array.isArray(agentDirCopies)) completedExtras.agentDirFiles = await copiedAgentDirFiles(extras);
  return { ...place.definition, extras: completedExtras };
}

/**
 * The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent
 * dir. A listed path that does not exist is skipped; one that is invalid or unreadable rejects `invalid_input`.
 */
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>> {
  const agentDirectory = piAgentDir();
  const files: Record<string, string> = {};
  for (const copy of checkedAgentDirCopies(extras)) {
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

/** The `agentDirCopies` of `extras`; throws `invalid_input` when one leaves the agent dir or is no path a copy may have. */
export function checkedAgentDirCopies(extras: Json | undefined): string[] {
  if (!isPlainObject(extras)) return [];
  const issues: string[] = [];
  const copies = readAgentDirCopies(extras, "extras", issues);
  if (issues.length > 0) throw new EngineError("invalid_input", issues.join("; "));
  return copies;
}

/** The layer that listed each extension, in the order of the definition. */
function extensionSources(provenance: ResolvedPlace["provenance"]): PlaceSource[] {
  const listed = provenance.filter(({ field, item, hiddenBy }) => {
    return field === EXTENSIONS_FIELD && item !== undefined && hiddenBy === undefined;
  });
  return listed.map((entry) => entry.from);
}

/** A relative path starts at the folder of `listedBy`. */
function absoluteExtension(extension: Json, listedBy: PlaceSource | undefined): Json {
  if (typeof extension !== "string") return extension;
  const path = expandHome(extension);
  if (isAbsolute(path)) return path;
  const layerPath = listedBy !== undefined && "path" in listedBy ? listedBy.path : undefined;
  if (layerPath === undefined) throw new EngineError("invalid_input", `extension ${extension} is relative, but no place file listed it`);
  return resolve(dirname(layerPath), path);
}

/** `path` itself when it is a file, every regular file below it when it is a directory; none when it does not exist. */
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

/** Symlinks below `directory` are left out. */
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
