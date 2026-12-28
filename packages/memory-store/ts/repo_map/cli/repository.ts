/**
 * Resolves the repository argument of the repo-map commands: a known repository name, else a directory inside a
 * repository (`./<dir>` where a name would win).
 */
import { statSync } from "node:fs";
import { repositoryRoot } from "../git.ts";
import { listRepositories, resolveStore } from "../index.ts";
import { findAvailableRepository } from "../visualize/graph.ts";

export interface SelectedRepository {
  store: string;
  /** Absolute: the recorded checkout of a known name, else the top level of the directory's worktree. */
  findRepositoryDir: () => Promise<string>;
}

function isDirectory(path: string): boolean {
  return statSync(path, { throwIfNoEntry: false })?.isDirectory() ?? false;
}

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

async function resolveRecordedStore(directory: string): Promise<string> {
  const { store, recordFailure } = await resolveStore(directory);
  if (recordFailure !== undefined) {
    throw new Error(`could not record the repository in "${directory}" in store "${store}": ${recordFailure.message}`, { cause: recordFailure });
  }
  return store;
}
