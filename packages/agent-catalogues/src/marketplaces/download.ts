// Puts what a marketplace offers into a temp folder for the library. A link that points outside it refuses the whole, as
// does a git submodule that a skill, or a plugin's agents, commands or skills, would come from.
import { mkdir, mkdtemp, readdir, readFile, readlink, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, dirname, join, relative } from "node:path";
import { EngineError, type LibraryItemKind } from "harness-bridge";
import type { LoadedContent } from "../types";
import { checkOutTree, fetchCommit, FOLDER_MODE, listTree } from "./git";
import { isPlainObject, mergedManifest, PLUGIN_MANIFEST, type Manifest, type Offer, type Place } from "./marketplace";

const SUBMODULE_MODE = "160000";
const READ_PLUGIN_FOLDERS = /^(agents|commands|skills)(\/|$)/;

export async function download(offer: Offer, marketplaceCopy: string, signal?: AbortSignal): Promise<LoadedContent> {
  const { entry, place, addedManifestFields } = offer;
  const directory = await realpath(await mkdtemp(join(tmpdir(), "gigachad-catalogue-")));
  const release = () => rm(directory, { recursive: true, force: true });
  try {
    // The library names a skill without a name after its folder, so the folder keeps its name.
    const folder = join(directory, "content", basename(place.folder || place.repository));
    await mkdir(folder, { recursive: true });
    const { gitDirectory, tree } = await contentTree(place, marketplaceCopy, join(directory, "repository"), signal);
    await refuseMissingParts(gitDirectory, tree, entry.kind);
    await checkOutTree({ gitDirectory, tree, folder, scratchFolder: directory, signal });
    await refuseLinksToOutside(folder);

    if (addedManifestFields === null) return { content: { kind: "skill", path: folder }, origin: entry.origin, release };
    await writeManifest(folder, addedManifestFields);
    return { content: { kind: "agent", path: folder }, origin: entry.origin, release };
  } catch (error) {
    await release();
    throw error;
  }
}

async function contentTree(
  place: Place,
  marketplaceCopy: string,
  newRepository: string,
  signal?: AbortSignal,
): Promise<{ gitDirectory: string; tree: string }> {
  if (place.tree !== null) return { gitDirectory: marketplaceCopy, tree: place.tree };

  const { repository: url, commit, folder } = place;
  await fetchCommit({ url, commit, gitDirectory: newRepository, signal, isFetchingFilesLater: true });
  const entries = await listTree(newRepository, commit);
  const tree = entries.find(({ mode, path }) => mode === FOLDER_MODE && path === folder);
  if (tree === undefined) {
    throw new EngineError("invalid_input", `${url} has no folder "${folder}" at the commit its marketplace names`);
  }
  return { gitDirectory: newRepository, tree: tree.hash };
}

async function refuseMissingParts(gitDirectory: string, tree: string, kind: LibraryItemKind): Promise<void> {
  const submodules = (await listTree(gitDirectory, tree)).filter(({ mode }) => mode === SUBMODULE_MODE);
  const missing = submodules.find(({ path }) => kind === "skill" || READ_PLUGIN_FOLDERS.test(path));
  if (missing === undefined) return;
  const message = `It is not complete: its folder "${missing.path}" is kept in a further repository`;
  throw new EngineError("invalid_input", message);
}

async function refuseLinksToOutside(folder: string): Promise<void> {
  const entries = await readdir(folder, { recursive: true, withFileTypes: true });
  for (const link of entries.filter((entry) => entry.isSymbolicLink())) {
    const path = join(link.parentPath, link.name);
    const target = await realpath(path).catch(() => null);
    const isInside = target !== null && relative(folder, target).split("/")[0] !== "..";
    if (isInside) continue;
    const message = `Its link "${relative(folder, path)}" points to "${await readlink(path)}", which is not part of it`;
    throw new EngineError("invalid_input", message);
  }
}

async function writeManifest(folder: string, addedFields: Manifest): Promise<void> {
  const path = join(folder, PLUGIN_MANIFEST);
  const text = await readFile(path, "utf8").catch(() => "{}");
  const manifest = mergedManifest(parsedManifest(text), addedFields);
  await mkdir(dirname(path), { recursive: true });
  await writeFile(path, JSON.stringify(manifest, null, 2));
}

function parsedManifest(text: string): Manifest {
  const invalid = new EngineError("invalid_input", `Its ${PLUGIN_MANIFEST} is no JSON object`);
  try {
    const manifest: unknown = JSON.parse(text);
    if (isPlainObject(manifest)) return manifest;
  } catch {
    throw invalid;
  }
  throw invalid;
}
