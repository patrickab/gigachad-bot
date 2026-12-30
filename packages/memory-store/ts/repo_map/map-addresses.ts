/** Turns what an agent names (a full path, a folder ID or `<folder ID>/<file name>`) into full paths of one tree. */
import { directoriesWithId } from "./folder-ids.ts";
import { directoriesHolding, readFolderMoves } from "./folder-moves.ts";
import { headCommit, repositoryRoot, trackedFiles, trackedFilesAt } from "./git.ts";
import { compareCodeUnits, ROOT_DIRECTORY } from "./paths.ts";
import type { DirectoryPath } from "./types.ts";

/** A folder ID (the start of a sha256 in hex), alone or followed by the name of a file in that folder. */
const FOLDER_ID_ADDRESS = /^(?<id>[0-9a-f]+)(?:\/(?<fileName>[^/]+))?$/;

export type MapAddress =
  | { address: string; state: "found"; path: string }
  | { address: string; state: "moved"; from: DirectoryPath; to: DirectoryPath[] }
  | { address: string; state: "ambiguous"; candidates: DirectoryPath[] }
  | { address: string; state: "unknown" };

interface AddressableTree {
  files: ReadonlySet<string>;
  directories: ReadonlySet<DirectoryPath>;
}

type FolderMoves = Awaited<ReturnType<typeof readFolderMoves>>;

/** The full path of each address in the tree of `options.commit`, else of the working tree, in the order given. */
export async function resolveMapAddresses(
  repositoryDir: string,
  addresses: readonly string[],
  options: { commit?: string } = {},
): Promise<MapAddress[]> {
  const tree = await readAddressableTree(repositoryDir, options.commit);
  let folderMoves: Promise<FolderMoves> | undefined;
  const readFolderMovesOnce = async (): Promise<FolderMoves> => {
    folderMoves ??= readFolderMoves(repositoryDir, options.commit ?? (await headCommit(repositoryDir)));
    return folderMoves;
  };

  const resolved: MapAddress[] = [];
  for (const address of addresses) resolved.push(await resolveAddress(address, tree, readFolderMovesOnce));
  return resolved;
}

/** Every tracked file and its directories, also those the map leaves out. */
async function readAddressableTree(repositoryDir: string, commit: string | undefined): Promise<AddressableTree> {
  const files =
    commit === undefined ? await trackedFiles(await repositoryRoot(repositoryDir)) : await trackedFilesAt(repositoryDir, commit);
  return { files: new Set(files), directories: new Set(files.flatMap(directoriesHolding)) };
}

async function resolveAddress(
  address: string,
  tree: AddressableTree,
  readFolderMovesOnce: () => Promise<FolderMoves>,
): Promise<MapAddress> {
  const path = address.replace(/\/$/, "");
  if (tree.files.has(path) || tree.directories.has(path)) return { address, state: "found", path };

  const { id, fileName } = FOLDER_ID_ADDRESS.exec(path)?.groups ?? {};
  if (id === undefined) return { address, state: "unknown" };

  const directories = directoriesWithId(tree.directories, id);
  if (directories.length > 1) return { address, state: "ambiguous", candidates: directories.sort(compareCodeUnits) };
  const [directory] = directories;
  if (directory !== undefined) return resolveInDirectory(address, directory, fileName, tree);

  return resolveGoneDirectory(address, id, tree, await readFolderMovesOnce());
}

function resolveInDirectory(
  address: string,
  directory: DirectoryPath,
  fileName: string | undefined,
  tree: AddressableTree,
): MapAddress {
  if (fileName === undefined) return { address, state: "found", path: directory };
  const filePath = directory === ROOT_DIRECTORY ? fileName : `${directory}/${fileName}`;
  return tree.files.has(filePath) ? { address, state: "found", path: filePath } : { address, state: "unknown" };
}

function resolveGoneDirectory(address: string, id: string, tree: AddressableTree, folderMoves: FolderMoves): MapAddress {
  const goneDirectories = directoriesWithId(folderMoves.keys(), id);
  if (goneDirectories.length > 1) return { address, state: "ambiguous", candidates: goneDirectories.sort(compareCodeUnits) };
  const [from] = goneDirectories;
  if (from === undefined) return { address, state: "unknown" };
  // The index may lack a directory that the commit whose history was read still holds
  const to = folderMoves.get(from)!.filter((directory) => tree.directories.has(directory));
  return { address, state: "moved", from, to };
}
