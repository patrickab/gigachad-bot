/**
 * `repo-map init` and its undo: move a checkout's store between memory-store's root and `.repo-map/` inside the
 * checkout, and place or remove repo-map's block in the checkout's AGENTS.md.
 *
 * - Each answers the changes it made as lines; none = nothing changed, so a second run of the same command is a no-op
 * - The AGENTS.md text is computed (markers checked by `withAgentsBlock`) before anything changes: malformed markers
 *   throw with nothing moved and nothing written
 * - Moves only repo-map's files (`overviews.jsonl` and the `.jsonl` logs under `overviews/` and `notes/`), byte for byte;
 *   lock files and other tools' entries of the outside store stay where they are
 * - Order of init: copy every file, write the marker `.gitignore`, then remove the outside files, so an interrupted
 *   run loses no version; undo removes the marker first, so an interrupted undo leaves an uninitialised checkout
 * - Starts no git process that writes: the top-level and the store's name come from ts/git.ts, initialisation from ts/store.ts
 * - Consumes ts/init/agents-block.ts, ts/store.ts and ts/git.ts; used by ts/cli/init.ts
 */
import { copyFile, mkdir, readdir, readFile, rm, stat, unlink, writeFile } from "node:fs/promises";
import { dirname, join, relative } from "node:path";
import { defaultRoot, ifMissing } from "memory-store";
import { IN_REPOSITORY_STORE_DIRECTORY, repoStoreName, repositoryRoot } from "../git.ts";
import { prepareStoreForAppend, resolveStore, type ResolvedStore } from "../store.ts";
import type { StoreOptions } from "../types.ts";
import { AGENTS_BLOCK_START, withAgentsBlock } from "./agents-block.ts";

const AGENTS_FILE = "AGENTS.md";
const LEGACY_LOG_FILE = "overviews.jsonl";
const LOG_DIRECTORIES = ["overviews", "notes"];
const REPO_MAP_ENTRIES = [LEGACY_LOG_FILE, ...LOG_DIRECTORIES];
const LOG_EXTENSION = ".jsonl";
const IGNORE_FILE = ".gitignore";
/** Ignore every file under the store but its logs and this file; `!*\/` lets git descend into the log directories. */
const IGNORE_RULES = `*\n!*/\n!*${LOG_EXTENSION}\n!${IGNORE_FILE}\n`;

export const AGENTS_BLOCK_BODY = [
  "## Repository map",
  "",
  `The map of this repository (directory overviews and file notes) lives in \`${IN_REPOSITORY_STORE_DIRECTORY}/\` and is committed with the code.`,
  "",
  "- `repo-map map` prints the module map; `repo-map page <directory>` and `repo-map note <path>` print one directory or file",
  "- Source is authoritative, the map is context",
].join("\n");

/** Move the outside store of the checkout of `checkoutDir` into it and add repo-map's block to AGENTS.md; answer the changes. */
export async function init(checkoutDir: string, options: Partial<StoreOptions> = {}): Promise<string[]> {
  const topLevel = await repositoryRoot(checkoutDir);
  const agentsFile = join(topLevel, AGENTS_FILE);
  const agentsText = await ifMissing(readFile(agentsFile, "utf8"), null);
  const nextAgentsText = withAgentsBlock(agentsText ?? "", AGENTS_BLOCK_BODY);

  const changes: string[] = [];
  const store = await resolveStore(topLevel, options);
  if (!store.inRepository) changes.push(...(await moveStoreIntoCheckout(store, join(topLevel, IN_REPOSITORY_STORE_DIRECTORY))));
  if (nextAgentsText !== agentsText) {
    await writeFile(agentsFile, nextAgentsText);
    const hasHadBlock = agentsText?.includes(AGENTS_BLOCK_START) ?? false;
    changes.push(`${hasHadBlock ? "replaced" : "added"} repo-map's block in ${agentsFile}`);
  }
  return changes;
}

/** Move the in-repository store of the checkout of `checkoutDir` back to the outside store and remove repo-map's block; answer the changes. */
export async function undo(checkoutDir: string, options: Partial<StoreOptions> = {}): Promise<string[]> {
  const topLevel = await repositoryRoot(checkoutDir);
  const agentsFile = join(topLevel, AGENTS_FILE);
  const agentsText = await ifMissing(readFile(agentsFile, "utf8"), null);
  const nextAgentsText = agentsText === null ? null : withAgentsBlock(agentsText, null);

  const changes: string[] = [];
  const store = await resolveStore(topLevel, options);
  if (store.inRepository) changes.push(...(await moveStoreOutOfCheckout(store.directory, await outsideStore(topLevel, options))));
  if (nextAgentsText !== agentsText) {
    const isAgentsFileEmpty = nextAgentsText?.trim() === "";
    if (isAgentsFileEmpty) await unlink(agentsFile);
    else await writeFile(agentsFile, nextAgentsText as string);
    changes.push(`removed repo-map's block from ${agentsFile}${isAgentsFileEmpty ? " and deleted the file it left empty" : ""}`);
  }
  return changes;
}

async function moveStoreIntoCheckout(outside: ResolvedStore, storeDirectory: string): Promise<string[]> {
  const files = await repoMapFiles(outside.directory);
  await copyFiles(files, outside.directory, storeDirectory);
  await mkdir(storeDirectory, { recursive: true });
  await writeFile(join(storeDirectory, IGNORE_FILE), IGNORE_RULES);
  await removeRepoMapEntries(outside.directory);

  const changes = files.length === 0 ? [] : [`moved ${files.length} files from ${outside.directory} to ${storeDirectory}`];
  return [...changes, `wrote ${join(storeDirectory, IGNORE_FILE)}`];
}

async function moveStoreOutOfCheckout(storeDirectory: string, outside: ResolvedStore): Promise<string[]> {
  if (await holdsRepoMapEntries(outside.directory)) {
    throw new Error(`the outside store ${outside.directory} already holds repo-map's files; move or remove them first`);
  }
  const files = await repoMapFiles(storeDirectory);
  await prepareStoreForAppend(outside);
  await copyFiles(files, storeDirectory, outside.directory);
  await unlink(join(storeDirectory, IGNORE_FILE));
  await rm(storeDirectory, { recursive: true, force: true });
  return [`moved ${files.length} files from ${storeDirectory} to ${outside.directory}`, `removed ${storeDirectory}`];
}

/** The store resolveStore answers for the checkout when it is not initialised. */
async function outsideStore(topLevel: string, options: Partial<StoreOptions>): Promise<ResolvedStore> {
  const store = options.store ?? (await repoStoreName(topLevel));
  return { store, root: options.root, directory: join(options.root ?? defaultRoot(), store), inRepository: false };
}

/** The store-relative paths of repo-map's logs under `storeDirectory`. */
async function repoMapFiles(storeDirectory: string): Promise<string[]> {
  const legacyLog = await ifMissing(stat(join(storeDirectory, LEGACY_LOG_FILE)), null);
  const files = legacyLog?.isFile() ? [LEGACY_LOG_FILE] : [];
  for (const logDirectory of LOG_DIRECTORIES) {
    const entries = await ifMissing(readdir(join(storeDirectory, logDirectory), { recursive: true, withFileTypes: true }), []);
    const logs = entries.filter((entry) => entry.isFile() && entry.name.endsWith(LOG_EXTENSION));
    files.push(...logs.map((entry) => relative(storeDirectory, join(entry.parentPath, entry.name))));
  }
  return files.sort();
}

async function copyFiles(files: readonly string[], sourceDirectory: string, targetDirectory: string): Promise<void> {
  for (const file of files) {
    const target = join(targetDirectory, file);
    await mkdir(dirname(target), { recursive: true });
    await copyFile(join(sourceDirectory, file), target);
  }
}

async function holdsRepoMapEntries(storeDirectory: string): Promise<boolean> {
  const entries = await Promise.all(REPO_MAP_ENTRIES.map((entry) => ifMissing(stat(join(storeDirectory, entry)), null)));
  return entries.some((entry) => entry !== null);
}

async function removeRepoMapEntries(storeDirectory: string): Promise<void> {
  for (const entry of REPO_MAP_ENTRIES) await rm(join(storeDirectory, entry), { recursive: true, force: true });
}
