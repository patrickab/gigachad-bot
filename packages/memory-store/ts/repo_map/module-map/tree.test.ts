import { afterEach, describe, expect, test } from "bun:test";
import { unlinkSync } from "node:fs";
import { join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, git, writeRepositoryFile } from "./test-support.ts";
import { isRenderedPath, readGraphFiles, readTree, readTreeAt } from "./tree.ts";

afterEach(cleanUpTestWorld);

describe("isRenderedPath", () => {
  test.each([
    [".docs/module-map.md", true],
    [".docs/map/ts.md", true],
    [".docs/map/ts/cli.ts.md", true],
    [".docs/map.md", false],
    [".docs/other.md", false],
    [".docs/module-map.md.bak", false],
    ["docs/map/x.md", false],
    ["sub/.docs/map/x.md", false],
    ["sub/.docs/module-map.md", false],
  ])("%s -> %p", (path, expected) => {
    expect(isRenderedPath(path)).toBe(expected);
  });
});

describe("the .docs folder", () => {
  test(".docs/x.md is in no tree, nor in the graph files; a nested .docs stays", async () => {
    const root = createRepository();
    for (const path of [".docs/x.md", ".docs/adr/1.md", "sub/.docs/y.md", "src/a.ts"]) writeRepositoryFile(root, path, "x\n");
    const commit = commitAll(root, "files");

    const expectedPaths = ["src/", "src/a.ts", "sub/", "sub/.docs/", "sub/.docs/y.md"];
    expect((await readTree(root)).paths).toEqual(expectedPaths);
    expect((await readTreeAt(root, commit)).paths).toEqual(expectedPaths);
    expect(await readGraphFiles(root)).toEqual(["src/a.ts", "sub/.docs/y.md"]);
  });
});

describe("rendered files", () => {
  const rendered = [".docs/module-map.md", ".docs/map/ts.md", ".docs/map/ts/a.ts.md"];

  test("are no paths of readTree and readTreeAt, nor is any other file of .docs", async () => {
    const root = createRepository();
    for (const path of [...rendered, ".docs/other.md", "src/a.ts"]) writeRepositoryFile(root, path, "x\n");
    const commit = commitAll(root, "files");

    const expectedPaths = ["src/", "src/a.ts"];
    expect((await readTree(root)).paths).toEqual(expectedPaths);
    expect((await readTreeAt(root, commit)).paths).toEqual(expectedPaths);
  });

  test("leave no .docs folder when nothing else is in it", async () => {
    const root = createRepository();
    for (const path of [...rendered, "src/a.ts"]) writeRepositoryFile(root, path, "x\n");
    const commit = commitAll(root, "files");

    expect((await readTree(root)).paths).toEqual(["src/", "src/a.ts"]);
    expect((await readTreeAt(root, commit)).paths).toEqual(["src/", "src/a.ts"]);
  });
});

describe("readTree", () => {
  test("lists index files and their folders root-relative, folders before their content", async () => {
    const root = createRepository();
    for (const path of ["README.md", "ts/git.ts", "ts/module-map/tree.ts"]) writeRepositoryFile(root, path, "x\n");
    commitAll(root, "files");
    writeRepositoryFile(root, "ts/staged.ts", "x\n");
    git(root, "add", "ts/staged.ts");
    writeRepositoryFile(root, "notes.txt", "x\n");

    const tree = await readTree(join(root, "ts/module-map"));

    expect(tree.paths).toEqual(["README.md", "ts/", "ts/git.ts", "ts/module-map/", "ts/module-map/tree.ts", "ts/staged.ts"]);
    expect(tree.excluded).toEqual([]);
  });

  test("leaves out what .repomapignore matches and the folders it empties", async () => {
    const root = createRepository();
    const files = ["docs/a.md", "docs/sub/b.md", "a.lock", "keep.lock", "src/x.ts", "src/gen/out.lock"];
    for (const path of files) writeRepositoryFile(root, path, "x\n");
    writeRepositoryFile(root, ".repomapignore", "docs/\n*.lock\n!keep.lock\n");
    commitAll(root, "files");

    const tree = await readTree(root);

    const leftOut = ["a.lock", "docs/", "docs/a.md", "docs/sub/", "docs/sub/b.md", "src/gen/", "src/gen/out.lock"];
    expect(tree.paths).toEqual(expect.arrayContaining([".repomapignore", "keep.lock", "src/", "src/x.ts"]));
    expect(tree.excluded).toEqual(leftOut);
    expect(tree.paths.filter((path) => tree.excluded.includes(path))).toEqual([]);
  });

  test("leaves out the defaults of every repository and submodules; .repomapignore brings files back", async () => {
    const root = createRepository();
    const files = ["bun.lock", "LICENSE", "a.png", "logo.svg", "src/vendor/lib.js", "src/fixtures/a.ts", "generated/api.ts", "src/x.ts"];
    for (const path of files) writeRepositoryFile(root, path, "x\n");
    const firstCommit = commitAll(root, "files");
    git(root, "update-index", "--add", "--cacheinfo", `160000,${firstCommit},submodule`);
    git(root, "commit", "-q", "-m", "submodule");
    const commit = git(root, "rev-parse", "HEAD");

    expect((await readTree(root)).paths).toEqual(["src/", "src/x.ts"]);
    expect((await readTreeAt(root, commit)).paths).toEqual(["src/", "src/x.ts"]);

    writeRepositoryFile(root, ".repomapignore", "!logo.svg\n!vendor/\n");
    expect((await readTree(root)).paths).toEqual(["logo.svg", "src/", "src/vendor/", "src/vendor/lib.js", "src/x.ts"]);
    expect(await readGraphFiles(root)).toEqual([...files].sort());
  });

  test("always leaves out test files and test folders", async () => {
    const root = createRepository();
    const testFiles = ["src/a.test.ts", "src/b.spec.js", "src/c_test.go", "src/test_d.py", "test/e.ts", "tests/b.ts", "src/__tests__/c.ts"];
    const otherFiles = ["src/a.ts", "src/test-kit.ts", "src/test_helper.rb"];
    for (const path of [...testFiles, ...otherFiles]) writeRepositoryFile(root, path, "x\n");
    commitAll(root, "files");

    const tree = await readTree(root);

    expect(tree.paths).toEqual(["src/", "src/a.ts", "src/test-kit.ts", "src/test_helper.rb"]);
    expect(tree.excluded).toEqual([
      "src/__tests__/",
      "src/__tests__/c.ts",
      "src/a.test.ts",
      "src/b.spec.js",
      "src/c_test.go",
      "src/test_d.py",
      "test/",
      "test/e.ts",
      "tests/",
      "tests/b.ts",
    ]);
  });
});

describe("readTreeAt", () => {
  test("applies readTree's rule to the commit, not to the index or the disk", async () => {
    const root = createRepository();
    for (const path of ["src/a.ts", "src/a.test.ts", "src/deleted.ts", "gen/x.lock", "docs/a.md"]) {
      writeRepositoryFile(root, path, "x\n");
    }
    writeRepositoryFile(root, ".repomapignore", "gen/\n");
    const commit = commitAll(root, "files");
    writeRepositoryFile(root, "src/staged.ts", "x\n");
    git(root, "add", "src/staged.ts");
    unlinkSync(join(root, "src/deleted.ts"));
    writeRepositoryFile(root, ".repomapignore", "docs/\n");

    const tree = await readTreeAt(join(root, "src"), commit);

    expect(tree.paths).toEqual([".repomapignore", "docs/", "docs/a.md", "src/", "src/a.ts", "src/deleted.ts"]);
    expect(tree.excluded).toEqual(["gen/", "gen/x.lock", "src/a.test.ts"]);
  });
});

describe("readGraphFiles", () => {
  test("keeps test files, leaves out rendered and ignored files, and leaves readTree as it is", async () => {
    const root = createRepository();
    const files = ["src/a.ts", "src/a.test.ts", "tests/helper.ts", ".docs/module-map.md", "gen/out.ts"];
    for (const path of files) writeRepositoryFile(root, path, "x\n");
    writeRepositoryFile(root, ".repomapignore", "gen/\n");
    commitAll(root, "files");

    expect(await readGraphFiles(root)).toEqual([".repomapignore", "src/a.test.ts", "src/a.ts", "tests/helper.ts"]);
    expect((await readTree(root)).paths).toEqual([".repomapignore", "src/", "src/a.ts"]);
  });
});
