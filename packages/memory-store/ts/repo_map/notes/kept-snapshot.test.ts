/** Tests that the kept snapshot is read again exactly when something it was read from changed. */
import { afterEach, beforeEach, expect, spyOn, test, type Mock } from "bun:test";
import { FILE_TIME_STEP_MS } from "../file-reads.ts";
import { cleanUpTestWorld, createCommittedRepository, createTemporaryDirectory, git, writeRepositoryFile, writeTestNote, writeTestOverview } from "../module-map/test-support.ts";
import type { KnownRepository } from "../types.ts";
import type { Author } from "../types.ts";
import { createSnapshotKeeper, type KeptSnapshot } from "./kept-snapshot.ts";
import * as snapshotModule from "./snapshot.ts";

const STORE = "repo";
const author: Author = { role: "coder", id: "c-1" };
const { readRepository } = snapshotModule;

let repositoryReads: Mock<typeof snapshotModule.readRepository>;

beforeEach(() => {
  repositoryReads = spyOn(snapshotModule, "readRepository");
});

afterEach(() => {
  repositoryReads.mockRestore();
  cleanUpTestWorld();
});

interface World {
  repository: KnownRepository;
  options: { store: string; root: string };
}

function createWorld(): World {
  const { repositoryDir } = createCommittedRepository({
    "src/a.ts": 'import { b } from "./b";\n',
    "src/b.ts": "export const b = 1;\n",
  });
  return {
    repository: { name: STORE, checkoutDir: repositoryDir, isAvailable: true },
    options: { store: STORE, root: createTemporaryDirectory() },
  };
}

/** Let the files written so far grow old enough that a read trusts their times. */
async function letFilesSettle(): Promise<void> {
  await Bun.sleep(2 * FILE_TIME_STEP_MS);
}

async function writeNoteOfB({ repository, options }: World): Promise<void> {
  await writeTestNote(repository.checkoutDir, "src/b.ts", { summary: "The constant b." }, { ...options, author });
}

async function writeOverviewOf(directory: string, { repository, options }: World): Promise<void> {
  await writeTestOverview(repository.checkoutDir, directory, { summary: "The sources." }, { ...options, author });
}

test("an unchanged repository is read once, also by concurrent requests", async () => {
  const { repository, options } = createWorld();
  const keeper = createSnapshotKeeper(options.root);
  await letFilesSettle();

  const [first, concurrent] = await Promise.all([keeper.read(repository), keeper.read(repository)]);
  const later = await keeper.read(repository);

  expect(repositoryReads).toHaveBeenCalledTimes(1);
  expect(concurrent).toEqual(first);
  expect(later).toEqual(first);
});

test("a file rewritten with the same size right around a read shows in the next request; once quiet, nothing is read again", async () => {
  const { repository, options } = createWorld();
  const writeVersion = (version: number) => writeRepositoryFile(repository.checkoutDir, "src/b.ts", `// Version ${version}.\n`);
  const summaryOfB = ({ snapshot }: KeptSnapshot) => snapshot.files.find((file) => file.path === "src/b.ts")!.summary;
  const keeper = createSnapshotKeeper(options.root);
  await letFilesSettle();

  repositoryReads.mockImplementationOnce(async (...request) => {
    writeVersion(1);
    return readRepository(...request);
  });
  const during = await keeper.read(repository);
  await letFilesSettle();
  const next = await keeper.read(repository);
  expect(repositoryReads).toHaveBeenCalledTimes(2);
  expect(next.fingerprint).toBe(during.fingerprint);

  repositoryReads.mockImplementationOnce(async (...request) => {
    const snapshot = await readRepository(...request);
    writeVersion(3);
    return snapshot;
  });
  writeVersion(2);
  expect(summaryOfB(await keeper.read(repository))).toBe("Version 2.");
  await letFilesSettle();
  expect(summaryOfB(await keeper.read(repository))).toBe("Version 3.");

  repositoryReads.mockClear();
  await keeper.read(repository);
  expect(repositoryReads).not.toHaveBeenCalled();
});

test("a move of HEAD that leaves the index alone is read again: a renamed folder then shows its overview", async () => {
  const world = createWorld();
  const { repository, options } = world;
  const { checkoutDir } = repository;
  const carriedFromOfLib = ({ snapshot }: KeptSnapshot) => snapshot.directories.find((directory) => directory.path === "lib")?.overview?.carriedFrom;
  await writeOverviewOf("src", world);
  git(checkoutDir, "mv", "src", "lib");
  const renamed = git(checkoutDir, "commit-tree", git(checkoutDir, "write-tree"), "-p", "HEAD", "-m", "rename");
  const keeper = createSnapshotKeeper(options.root);
  await letFilesSettle();
  expect(carriedFromOfLib(await keeper.read(repository))).toBeUndefined();

  git(checkoutDir, "update-ref", "HEAD", renamed);

  expect(carriedFromOfLib(await keeper.read(repository))).toBe("src");
});

const CHANGES: [string, (world: World) => void | Promise<void>][] = [
  ["a source file", ({ repository }) => writeRepositoryFile(repository.checkoutDir, "src/b.ts", "export const b = 1;\nexport const c = 2;\n")],
  ["the ignore file", ({ repository }) => writeRepositoryFile(repository.checkoutDir, ".repomapignore", "src/b.ts\n")],
  [
    "the git index",
    ({ repository }) => {
      writeRepositoryFile(repository.checkoutDir, "src/new.ts", "export const added = 1;\n");
      git(repository.checkoutDir, "add", "src/new.ts");
    },
  ],
  ["a note", writeNoteOfB],
  ["an overview", (world) => writeOverviewOf("src", world)],
  ["the root's overview", (world) => writeOverviewOf("", world)],
];

test.each(CHANGES)("a change of %s is read again, once", async (_name, change) => {
  const world = createWorld();
  const { repository, options } = world;
  const keeper = createSnapshotKeeper(options.root);
  const before = await keeper.read(repository);

  await change(world);
  await letFilesSettle();
  repositoryReads.mockClear();
  const after = await keeper.read(repository);
  await keeper.read(repository);

  expect(repositoryReads).toHaveBeenCalledTimes(1);
  expect(after.fingerprint).not.toBe(before.fingerprint);
  expect(after.snapshot).not.toEqual(before.snapshot);
  expect(after.snapshot).toEqual(await snapshotModule.readRepository(repository.checkoutDir, options));
});
