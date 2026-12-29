/** Tests of ./directory-views.ts on temporary repositories with stored notes and overviews. */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { readRepository } from "../index.ts";
import {
  cleanUpTestWorld,
  createCommittedRepository,
  createTemporaryDirectory,
  setTestEnvironment,
  writeTestNote,
  writeTestOverview,
} from "../module-map/test-support.ts";
import {
  readDirectoryViewTexts,
  type SizedDirectory,
} from "./directory-views.ts";
import { groupUpToTarget } from "./split.ts";

beforeEach(() => {
  setTestEnvironment("MEMORY_STORE_ROOT", createTemporaryDirectory());
});

afterEach(cleanUpTestWorld);

test("groupUpToTarget keeps path order, opens a run before exceeding the target and leaves an oversized directory alone", () => {
  const directories: SizedDirectory[] = [
    { path: "a", tokens: 40 },
    { path: "b", tokens: 50 },
    { path: "c", tokens: 20 },
    { path: "d", tokens: 250 },
    { path: "e", tokens: 10 },
    { path: "f", tokens: 90 },
  ];

  const runs = groupUpToTarget(directories, 100);

  expect(runs.map((run) => run.map((directory) => directory.path))).toEqual([["a", "b"], ["c"], ["d"], ["e", "f"]]);
  expect(runs.flat()).toEqual(directories);
  expect(groupUpToTarget([], 100)).toEqual([]);
});

test("a directory's view text holds its files' notes, its subdirectories, its imports and its overview's version", async () => {
  const { repositoryDir } = createCommittedRepository({
    "src/app.ts": 'import { util } from "../lib/util.ts";\nimport { deep } from "./sub/deep.ts";\nexport const app = util + deep;\n',
    "src/sub/deep.ts": "export const deep = 1;\n",
    "lib/util.ts": "export const util = 1;\n",
    "cli/main.ts": 'import { app } from "../src/app.ts";\nconsole.log(app);\n',
  });
  await writeTestNote(repositoryDir, "src/app.ts", {
    summary: "App summary line.",
    description: "App description text.",
    consumes: ["util"],
    provides: ["app: the provided constant"],
    invariants: ["app stays constant"],
    state: ["none"],
    facts: ["sums two constants"],
    entry: "App entry line.",
  });
  // Children first: an overview goes stale when a child's overview changes
  await writeTestOverview(repositoryDir, "src/sub", { summary: 'Summary of "src/sub".', description: "Sub description text." });
  await writeTestOverview(repositoryDir, "src");
  const { directories } = await readRepository(repositoryDir);
  const sourceOverview = directories.find((directory) => directory.path === "src")!.overview!;

  const viewTexts = await readDirectoryViewTexts(repositoryDir, ["src"]);
  const sourceViewText = viewTexts.get("src") ?? "";

  const expectedContents = [
    "App summary line.",
    "App description text.",
    "app: the provided constant",
    "App entry line.",
    'Summary of "src/sub".',
    "Sub description text.",
    "Imports from:\n- lib/",
    "Imported by:\n- cli/",
    "- app.ts -> sub/deep.ts",
    "Consumes:\n- util\nProvides:\n- app: the provided constant\nInvariants:\n- app stays constant\nState:\n- none\nFacts:\n- sums two constants",
    sourceOverview.version,
  ];
  for (const expectedContent of expectedContents) expect(sourceViewText).toContain(expectedContent);
});

test("readDirectoryViewTexts rejects a path that is no directory of the map, naming it", async () => {
  const { repositoryDir } = createCommittedRepository({ "src/app.ts": "export const app = 1;\n" });

  await expect(readDirectoryViewTexts(repositoryDir, ["src", "nowhere"])).rejects.toThrow("nowhere");
});
