/**
 * The repository argument of the viewer `repo-map [<name>|<path>]` and of the commands `render`, `affected-tests` and
 * `populate`.
 *
 * - A known name (listRepositories) first, so it works from any working directory and wins over a directory of the
 *   same name (`./<dir>` names the directory); else an existing directory, whose repository `resolveStore` records;
 *   else a failure naming the argument and every known name
 * - A known repository that is not available fails naming its last path
 * - Loads no viewer module but visualize/graph.ts for the availability rule
 */
import { statSync } from "node:fs";
import { repositoryRoot } from "../git.ts";
import { listRepositories, resolveStore } from "../index.ts";
import { findAvailableRepository } from "../visualize/graph.ts";

/** The repository an argument selects: its store and its checkout's top level. */
export interface SelectedRepository {
  store: string;
  /** Absolute: the recorded checkout of a known name, else the top level of the worktree the directory lies in; resolved on demand. */
  findRepositoryDir: () => Promise<string>;
}

function isDirectory(path: string): boolean {
  return statSync(path, { throwIfNoEntry: false })?.isDirectory() ?? false;
}

/** The repository `repositoryArgument` names: a known name first, then the repository of an existing directory. */
export async function resolveRepositoryArgument(repositoryArgument: string): Promise<SelectedRepository> {
  const repositories = await listRepositories();
  const isKnownName = repositories.some((known) => known.name === repositoryArgument);
  if (isKnownName) {
    const known = findAvailableRepository(repositories, repositoryArgument);
    return { store: known.name, findRepositoryDir: async () => known.checkoutDir };
  }
  if (isDirectory(repositoryArgument)) {
    return { store: await resolveRecordedStore(repositoryArgument), findRepositoryDir: () => repositoryRoot(repositoryArgument) };
  }
  const knownNames = repositories.map((known) => known.name).join(", ") || "none";
  throw new Error(`"${repositoryArgument}" is no known repository and no directory; known repositories: ${knownNames}`);
}

/** The store of the repository in `directory`; fails when its checkout record could not be written. */
async function resolveRecordedStore(directory: string): Promise<string> {
  const { store, recordFailure } = await resolveStore(directory);
  if (recordFailure !== undefined) {
    throw new Error(`could not record the repository in "${directory}" in store "${store}": ${recordFailure.message}`, { cause: recordFailure });
  }
  return store;
}
