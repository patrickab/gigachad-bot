/** The map gaps and stale notes of a change (`map-gaps.ts`), against a real git repo and memory-store under the case's root. */
import { expect, test } from "bun:test";
import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { confirmOverview, readDirectories, readNote, writeNote, writeOverview, type Author } from "memory-store/repo-map";
import { git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "./core-test-kit.ts";
import { snapshotCommit } from "../base/git.ts";
import { confirmCarriedOverviews, headerlessFiles, staleMapPages, staleNotes, type StaleMapPages } from "./map-gaps.ts";
import { runCommand } from "../base/run.ts";

useCoreFixture();

const STORE = "repo";
const CODER: Author = { role: "coder", id: "task-1" };

/** Each file with its text; null deletes it. */
function writeFiles(repo: string, files: Record<string, string | null>): void {
  for (const [path, text] of Object.entries(files)) {
    if (text === null) {
      rmSync(join(repo, path));
      continue;
    }
    mkdirSync(dirname(join(repo, path)), { recursive: true });
    writeFileSync(join(repo, path), text);
  }
}

/** `src/a.ts` and `src/b.ts` with headers, `lib/c.ts` with one; `src` has an overview, `lib` and the root none. */
async function repoWithOverview(): Promise<string> {
  const repo = makeRepo();
  writeFiles(repo, { "src/a.ts": "/** A. */\nexport const a = 1;\n", "src/b.ts": "/** B. */\nexport const b = 2;\n", "lib/c.ts": "/** C. */\nexport const c = 3;\n" });
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "sources");
  await writeOverview({ store: STORE, repositoryDir: repo, directory: "src", base: null, author: CODER, parts: { summary: "The sources." } });
  return repo;
}

type MapGaps = StaleMapPages & { headerless: string[] };

const none: MapGaps = { headerless: [], staleOverviews: [], staleNotes: [] };
/** `changed`: null deletes the file; `rootOverview`: the root has an overview too, written before `committed`. */
const cases: { name: string; rootOverview?: boolean; committed?: Record<string, string>; changed: Record<string, string | null>; confirm?: boolean; expected: MapGaps }[] = [
  { name: "a changed code file without header is a gap", changed: { "tools/new.ts": "export const n = 1;\n" }, expected: { ...none, headerless: ["tools/new.ts"] } },
  { name: "a changed code file with a header is none", changed: { "tools/new.ts": "/** New. */\nexport const n = 1;\n" }, expected: none },
  { name: "changed .md and .json files are none", changed: { "tools/notes.md": "notes\n", "tools/data.json": "{}\n" }, expected: none },
  { name: "a test file is none", changed: { "tools/new.test.ts": "export {};\n" }, expected: none },
  {
    name: "an overview stale by a file the change added is a gap",
    changed: { "src/d.ts": "/** D. */\n" },
    expected: { ...none, staleOverviews: [{ directory: "src", reasons: [{ kind: "file_added", path: "src/d.ts" }] }] },
  },
  {
    name: "an overview stale by a header the change changed is a gap",
    changed: { "src/a.ts": "/** A, now different. */\nexport const a = 1;\n" },
    expected: { ...none, staleOverviews: [{ directory: "src", reasons: [{ kind: "header_changed", path: "src/a.ts" }] }] },
  },
  { name: "an overview stale only for a path outside the change is none", committed: { "src/a.ts": "/** A, changed before. */\n" }, changed: { "src/b.ts": "/** B. */\nexport const b = 22;\n" }, expected: none },
  { name: "a directory without overview is none", changed: { "lib/c.ts": "/** C, now different. */\n" }, expected: none },
  { name: "a changed path whose directory is absent at the commit is none", changed: { "lib/c.ts": null }, expected: none },
  {
    name: "an ancestor's overview stale by the change is a gap for that reason only, one stale for another reason is none",
    rootOverview: true,
    committed: { "src/a.ts": "/** A, changed before. */\n", "other/o.ts": "/** O. */\n" },
    changed: { "src/b.ts": "/** B. */\nexport const b = 22;\n", "tools/deep/new.ts": "/** New. */\n" },
    expected: { ...none, staleOverviews: [{ directory: "", reasons: [{ kind: "child_added", path: "tools" }] }] },
  },
  { name: "an overview the coder confirmed against its working tree is none", changed: { "src/d.ts": "/** D. */\n" }, confirm: true, expected: none },
];

test.each(cases)("$name", async ({ rootOverview, committed, changed, confirm, expected }) => {
  const repo = await repoWithOverview();
  if (rootOverview) await writeOverview({ store: STORE, repositoryDir: repo, directory: "", base: null, author: CODER, parts: { summary: "The repository." } });
  if (committed) {
    writeFiles(repo, committed);
    git(repo, "add", "-A");
    git(repo, "commit", "--quiet", "-m", "outside the change");
  }
  writeFiles(repo, changed);
  if (confirm) {
    const commit = await snapshotCommit(runCommand, repo, "coder's snapshot");
    const { directories } = await readDirectories(repo, { store: STORE, commit });
    const overview = directories.find((directory) => directory.path === "src")?.overview;
    await confirmOverview({ store: STORE, repositoryDir: repo, directory: "src", base: overview!.version, author: CODER, commit });
  }

  const commit = await snapshotCommit(runCommand, repo, "turn's snapshot");
  const paths = Object.keys(changed);
  const headerless = await headerlessFiles(repo, paths, { commit });
  expect({ headerless, ...(await staleMapPages(repo, paths, { store: STORE, commit })) }).toEqual(expected);
});

/** `src` is renamed to `moved`, uncommitted; `added` are files written there afterwards. */
const carriedCases: { name: string; added: Record<string, string>; paths: string[]; confirmed: string[]; carriedFrom: string | undefined }[] = [
  { name: "a current carried overview is stored under the new path", added: {}, paths: ["moved/a.ts"], confirmed: ["moved"], carriedFrom: undefined },
  { name: "a stale carried overview is not confirmed", added: { "moved/d.ts": "/** D. */\n" }, paths: ["moved/d.ts"], confirmed: [], carriedFrom: "src" },
  { name: "a carried overview of a folder outside the changed paths is not confirmed", added: {}, paths: ["lib/c.ts"], confirmed: [], carriedFrom: "src" },
];

test.each(carriedCases)("$name", async ({ added, paths, confirmed, carriedFrom }) => {
  const repo = await repoWithOverview();
  renameSync(join(repo, "src"), join(repo, "moved"));
  writeFiles(repo, added);
  const commit = await snapshotCommit(runCommand, repo, "turn's snapshot");

  expect(await confirmCarriedOverviews(repo, paths, { store: STORE, commit, author: CODER })).toEqual(confirmed);
  const { directories } = await readDirectories(repo, { store: STORE, commit });
  expect(directories.find((directory) => directory.path === "moved")?.overview?.carriedFrom).toBe(carriedFrom);
});

/** Each file noted by the coder at its committed content. */
async function writeNotes(repo: string, paths: string[]): Promise<void> {
  for (const path of paths) {
    const { contentHash } = await readNote(repo, path, { store: STORE });
    await writeNote({ store: STORE, repositoryDir: repo, path, contentHash: contentHash!, author: CODER, summary: `Note of ${path}.`, description: "", consumes: [], provides: [] });
  }
}

test.each([{ read: "at a snapshot commit" }, { read: "on the working tree" }])("staleNotes lists only the changed file whose note is stale, read $read", async ({ read }) => {
  const repo = makeRepo();
  writeFiles(repo, {
    "src/stale.ts": "/** Stale. */\nexport const s = 1;\n",
    "src/check.ts": '/** Check. */\nimport { d } from "./dep.ts";\nexport const c = d;\n',
    "src/dep.ts": "export const d = 1;\n",
    "src/current.ts": "/** Current. */\nexport const c = 1;\n",
    "src/deleted.ts": "/** Deleted. */\nexport const g = 1;\n",
    "src/a.test.ts": "export {};\n",
  });
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "sources");
  await writeNotes(repo, ["src/stale.ts", "src/check.ts", "src/current.ts", "src/deleted.ts"]);

  writeFiles(repo, { "src/stale.ts": "/** Stale. */\nexport const s = 2;\n", "src/dep.ts": "export const d = 2;\n", "src/a.test.ts": "export const t = 1;\n" });
  rmSync(join(repo, "src/deleted.ts"));
  const paths = ["src/a.test.ts", "src/check.ts", "src/current.ts", "src/deleted.ts", "src/dep.ts", "src/stale.ts"];
  const commit = read === "on the working tree" ? {} : { commit: await snapshotCommit(runCommand, repo, "turn's snapshot") };

  expect(await staleNotes(repo, paths, { store: STORE, ...commit })).toEqual(["src/stale.ts"]);
});
