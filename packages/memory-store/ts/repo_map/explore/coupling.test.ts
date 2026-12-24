/** Tests the coupling facts against small git repositories: what becomes a fact and what does not. */
import { afterEach, describe, expect, test } from "bun:test";
import { rmSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "../module-map/test-support.ts";
import { readCouplingFacts, type CouplingFacts } from "./coupling.ts";

afterEach(cleanUpTestWorld);

const REPEATED_CHANGES = 5;
const MASS_COMMIT_FILES = 60;

function createRepositoryWith(files: Record<string, string>): string {
  const repositoryDir = createRepository();
  commitFiles(repositoryDir, files);
  return repositoryDir;
}

function commitFiles(repositoryDir: string, files: Record<string, string>): void {
  for (const [path, content] of Object.entries(files)) writeRepositoryFile(repositoryDir, path, content);
  commitAll(repositoryDir, "change");
}

/** Commit a new content of all `paths` together, `times` times. */
function changeTogether(repositoryDir: string, paths: string[], times: number): void {
  for (let change = 1; change <= times; change += 1) {
    commitFiles(repositoryDir, Object.fromEntries(paths.map((path) => [path, `export const value = ${change};\n`])));
  }
}

function readFacts(repositoryDir: string): Promise<CouplingFacts> {
  return readCouplingFacts(repositoryDir, { store: "repo", root: createTemporaryDirectory() });
}

describe("imports", () => {
  test("a cycle across folders is found with all its files, one inside a folder is not", async () => {
    const repositoryDir = createRepositoryWith({
      "main.ts": 'import "./a/one";\nimport "./same/left";\n',
      "a/one.ts": 'import "../b/two";\n',
      "b/two.ts": 'import "../c/three";\n',
      "c/three.ts": 'import "../a/one";\nimport "../same/left";\n',
      "same/left.ts": 'import "./right";\n',
      "same/right.ts": 'import "./left";\n',
    });

    expect((await readFacts(repositoryDir)).importCycles).toEqual([["a/one.ts", "b/two.ts", "c/three.ts"]]);
  });

  test("file imports are grouped per ordered pair of folders, the root as `.`", async () => {
    const repositoryDir = createRepositoryWith({
      "main.ts": 'import "./a/one";\nimport "./a/two";\n',
      "a/one.ts": 'import "./two";\nimport "../b/three";\n',
      "a/two.ts": "",
      "b/three.ts": 'import "../a/two";\n',
      "b/three.test.ts": 'import "../a/one";\n',
    });

    expect((await readFacts(repositoryDir)).folderImports).toEqual([
      { from: ".", to: "a", imports: [{ from: "main.ts", to: "a/one.ts" }, { from: "main.ts", to: "a/two.ts" }] },
      { from: "a", to: "b", imports: [{ from: "a/one.ts", to: "b/three.ts" }] },
      { from: "b", to: "a", imports: [{ from: "b/three.ts", to: "a/two.ts" }] },
    ]);
  });

  test("an import past the outermost entry file that offers names is found, others are not", async () => {
    const repositoryDir = createRepositoryWith({
      "past.ts": 'import { deep } from "./feature/inner/deep";\n',
      "proper.ts": 'import { deep } from "./feature";\n',
      "feature/index.ts": 'export { deep } from "./inner/deep";\n',
      "feature/inside.ts": 'import { deep } from "./inner";\n',
      "feature/inner/index.ts": 'export { deep } from "./deep";\n',
      "feature/inner/deep.ts": "export const deep = 1;\n",
      "app.py": "from package.module import value\n",
      "package/__init__.py": "",
      "package/module.py": "value = 1\n",
    });

    const facts = await readFacts(repositoryDir);

    expect(facts.internalImports).toEqual([
      { from: "feature/index.ts", to: "feature/inner/deep.ts", entry: "feature/inner/index.ts" },
      { from: "past.ts", to: "feature/inner/deep.ts", entry: "feature/index.ts" },
    ]);
    expect(facts.folderImports).toContainEqual({ from: ".", to: "package", imports: [{ from: "app.py", to: "package/module.py" }] });
  });
});

describe("co-changes", () => {
  test("files of two folders that changed together repeatedly are a pair, the strongest first", async () => {
    const repositoryDir = createRepository();
    changeTogether(repositoryDir, ["a/one.ts", "b/one.ts", "a/neighbour.ts"], REPEATED_CHANGES);
    changeTogether(repositoryDir, ["c/two.ts", "d/two.ts"], REPEATED_CHANGES);
    changeTogether(repositoryDir, ["a/neighbour.ts"], 1);
    changeTogether(repositoryDir, ["c/two.ts"], 1);
    changeTogether(repositoryDir, ["d/two.ts"], 1);

    expect((await readFacts(repositoryDir)).coChanges).toEqual([
      { files: ["a/neighbour.ts", "b/one.ts"], together: 5, changes: [6, 5] },
      { files: ["a/one.ts", "b/one.ts"], together: 5, changes: [5, 5] },
      { files: ["c/two.ts", "d/two.ts"], together: 5, changes: [6, 6] },
    ]);
  });

  test("mass commits, a single common change and a small share of the changes make no pair", async () => {
    const repositoryDir = createRepository();
    const massPaths = Array.from({ length: MASS_COMMIT_FILES }, (_, index) => `mass${index}/file.ts`);
    changeTogether(repositoryDir, massPaths, REPEATED_CHANGES);
    changeTogether(repositoryDir, ["a/once.ts", "b/once.ts"], 1);
    changeTogether(repositoryDir, ["a/busy.ts", "b/busy.ts"], REPEATED_CHANGES);
    changeTogether(repositoryDir, ["a/busy.ts"], 4 * REPEATED_CHANGES);
    changeTogether(repositoryDir, ["b/busy.ts"], 4 * REPEATED_CHANGES);

    expect((await readFacts(repositoryDir)).coChanges).toEqual([]);
  });

  test("a deleted file is in no fact", async () => {
    const repositoryDir = createRepository();
    changeTogether(repositoryDir, ["a/kept.ts", "b/deleted.ts"], REPEATED_CHANGES);
    rmSync(join(repositoryDir, "b/deleted.ts"));
    commitFiles(repositoryDir, { "a/kept.ts": 'import "../b/deleted";\n' });

    expect(await readFacts(repositoryDir)).toEqual({ importCycles: [], folderImports: [], internalImports: [], coChanges: [] });
  });
});
