/** Tests of affectedTests on temporary repositories: the rule, test configurations, the Python src layout and conftest.py, the documentation exception, every row of `all` and `base`. */
import { afterEach, describe, expect, test } from "bun:test";
import { unlinkSync } from "node:fs";
import { join } from "node:path";
import { affectedTests, type AffectedTests } from "./affected-tests.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, git, writeRepositoryFile } from "./module-map/test-support.ts";

afterEach(cleanUpTestWorld);

/** A repository where `ts/a.test.ts` imports `ts/a.ts`, `ts/b.test.ts` reaches `ts/c.ts` through `ts/b.ts`, `ts/d.test.ts` reaches `ts/e.ts` through a test helper and `ts/f.test.ts` imports nothing changed. */
function createGraphRepository(): string {
  const root = createRepository();
  const files: Record<string, string> = {
    "README.md": "# Readme\n",
    "ts/a.ts": "export const a = 1;\n",
    "ts/a.test.ts": 'import { a } from "./a.ts";\nvoid a;\n',
    "ts/c.ts": "export const c = 1;\n",
    "ts/b.ts": 'import { c } from "./c.ts";\nexport const b = c;\n',
    "ts/b.test.ts": 'import { b } from "./b.ts";\nvoid b;\n',
    "ts/e.ts": "export const e = 1;\n",
    "ts/tests/helper.ts": 'import { e } from "../e.ts";\nexport const helper = e;\n',
    "ts/d.test.ts": 'import { helper } from "./tests/helper.ts";\nvoid helper;\n',
    "ts/f.test.ts": "export const f = 1;\n",
    "ts/tests/notes.md": "# Test data\n",
    "requirements.txt": "pytest\n",
    "ts/ignored.ts": "export const ignored = 1;\n",
    ".repomapignore": "ts/ignored.ts\n",
    "ts/gone.ts": "export const gone = 1;\n",
    "src/main.go": "package main\n",
    "src/lib.rs": "pub fn lib() {}\n",
    "pkg/__init__.py": "",
    "conftest.py": "",
    "config.yaml": "a: 1\n",
  };
  for (const [path, content] of Object.entries(files)) writeRepositoryFile(root, path, content);
  commitAll(root, "initial");
  return root;
}

function affectedBy(root: string, changedPaths: string[]): Promise<AffectedTests> {
  return affectedTests(root, { changedPaths }, { root: createTemporaryDirectory() });
}

describe("the rule", () => {
  test.each([
    ["a changed test file itself", ["ts/f.test.ts"], ["ts/f.test.ts"]],
    ["a test file importing the changed file", ["ts/a.ts"], ["ts/a.test.ts"]],
    ["through a map file", ["ts/c.ts"], ["ts/b.test.ts"]],
    ["through a test helper, which is listed too", ["ts/e.ts"], ["ts/d.test.ts", "ts/tests/helper.ts"]],
    ["a changed documentation file affects nothing", ["README.md", ".docs/x.ts"], []],
  ])("%s", async (_case, changedPaths, expectedTests) => {
    const root = createGraphRepository();
    expect(await affectedBy(root, changedPaths)).toEqual({ all: false, reason: null, tests: expectedTests });
  });

  test("an unrelated test file is not listed", async () => {
    const answer = await affectedBy(createGraphRepository(), ["ts/a.ts", "ts/c.ts"]);
    expect(answer).toEqual({ all: false, reason: null, tests: ["ts/a.test.ts", "ts/b.test.ts"] });
  });

  test("a file that parsed with errors makes the test files reaching it affected by any change", async () => {
    const root = createGraphRepository();
    writeRepositoryFile(root, "ts/b.ts", 'import { c } from "./c.ts";\nexport const b = (;\n');
    const answer = await affectedBy(root, ["ts/a.ts"]);
    expect(answer).toEqual({ all: false, reason: null, tests: ["ts/a.test.ts", "ts/b.test.ts"] });
  });
});

test("a module vitest's setup file imports affects every test below the setup file", async () => {
  const root = createGraphRepository();
  writeRepositoryFile(root, "ts/vitest.setup.ts", 'import "./c.ts";\n');
  commitAll(root, "vitest setup");

  const affected = await affectedBy(root, ["ts/c.ts"]);

  expect(affected.tests).toEqual(expect.arrayContaining(["ts/a.test.ts", "ts/f.test.ts"]));
});

describe("bun and vitest configurations", () => {
  const WEB_TESTS = ["web/globals.test.ts", "web/page.test.ts"];
  const TOOL_TESTS = ["tool/cli.test.ts", "tool/deep/run.test.ts"];
  const VITEST_CONFIGURATION = `import "./sequence.ts";
export default { test: { environment: "jsdom", globals: true, setupFiles: ["./prepare.ts"], runner: path.resolve(__dirname, "tools", "runner.ts") } };
`;

  /** `web` runs vitest, `tool` runs bun with a preload that imports the package `shared`; `docs/plain.test.ts` has no configuration. */
  function createConfiguredRepository(changedFiles: Record<string, string> = {}): string {
    const root = createRepository();
    const files: Record<string, string> = {
      "web/vitest.config.ts": VITEST_CONFIGURATION,
      "web/sequence.ts": "export const sequence = 1;\n",
      "web/prepare.ts": 'import "./matchers.ts";\n',
      "web/matchers.ts": "export const matchers = 1;\n",
      "web/tools/runner.ts": "export const runner = 1;\n",
      "web/button.ts": "export const button = 1;\n",
      "web/page.test.ts": 'import { test } from "vitest";\nimport "./button.ts";\nvoid test;\n',
      "web/globals.test.ts": "export const globals = 1;\n",
      "tool/bunfig.toml": '[test]\npreload = ["./before.ts"]\n',
      "tool/before.ts": 'import "shared/folder";\n',
      "tool/cli.ts": "export const cli = 1;\n",
      "tool/cli.test.ts": 'import { test } from "bun:test";\nimport "./cli.ts";\nvoid test;\n',
      "tool/deep/run.test.ts": 'import { test } from "bun:test";\nvoid test;\n',
      "shared/package.json": '{ "name": "shared", "exports": { "./folder": "./src/folder.ts" } }',
      "shared/src/folder.ts": 'import "./leaf.ts";\n',
      "shared/src/leaf.ts": "export const leaf = 1;\n",
      "shared/src/other.ts": "export const other = 1;\n",
      "docs/plain.test.ts": 'import { test } from "bun:test";\nvoid test;\n',
      ...changedFiles,
    };
    for (const [path, content] of Object.entries(files)) writeRepositoryFile(root, path, content);
    commitAll(root, "initial");
    return root;
  }

  test.each([
    ["a vitest setup file of another name", "web/prepare.ts", WEB_TESTS],
    ["a module it imports", "web/matchers.ts", WEB_TESTS],
    ["a vitest runner given as a built path", "web/tools/runner.ts", WEB_TESTS],
    ["a module the vitest configuration imports", "web/sequence.ts", WEB_TESTS],
    ["a bun preload", "tool/before.ts", TOOL_TESTS],
    ["a module it imports by its package's name", "shared/src/folder.ts", TOOL_TESTS],
    ["a module it reaches through that package", "shared/src/leaf.ts", TOOL_TESTS],
  ])("%s affects every test of its runner below the configuration", async (_case, changedPath, expectedTests) => {
    const answer = await affectedBy(createConfiguredRepository(), [changedPath]);
    expect(answer).toEqual({ all: false, reason: null, tests: expectedTests, bySetup: expectedTests });
  });

  test.each([
    ["a module of the vitest folder", "web/button.ts", ["web/page.test.ts"]],
    ["a module of the bun folder", "tool/cli.ts", ["tool/cli.test.ts"]],
    ["a module of the package the preload does not load", "shared/src/other.ts", []],
  ])("%s stays narrow", async (_case, changedPath, expectedTests) => {
    const answer = await affectedBy(createConfiguredRepository(), [changedPath]);
    expect(answer).toEqual({ all: false, reason: null, tests: expectedTests });
  });

  test.each([
    ["vitest", "web/vitest.config.ts", WEB_TESTS],
    ["bun", "tool/bunfig.toml", TOOL_TESTS],
  ])("a changed %s configuration answers all and names its tests", async (_case, changedPath, expectedTests) => {
    const answer = await affectedBy(createConfiguredRepository(), [changedPath]);
    expect(answer.reason).toStartWith(`${changedPath}: `);
    expect(answer.bySetup).toEqual(expectedTests);
  });

  test.each([
    ["a variable", "web/vitest.config.ts", "export default { test: { setupFiles: files } };\n"],
    ["a shorthand property", "web/vitest.config.ts", "export default { test: { setupFiles } };\n"],
    ["a spread", "web/vitest.config.ts", 'export default { test: { setupFiles: [...files, "./prepare.ts"] } };\n'],
    ["a path below an unknown folder", "web/vitest.config.ts", 'export default { test: { setupFiles: path.join(folder, "prepare.ts") } };\n'],
    ["a file that is not there", "web/vitest.config.ts", 'export default { test: { setupFiles: "./gone.ts" } };\n'],
    ["a syntax error", "web/vitest.config.ts", "export default { test: { ;\n"],
    ["a variable in a module it imports", "web/sequence.ts", "export const base = { setupFiles: files };\n"],
    ["broken TOML", "tool/bunfig.toml", "[test]\npreload = [\n"],
    ["a preload that is no text", "tool/bunfig.toml", "[test]\npreload = 1\n"],
  ])("a configuration with %s makes any change answer all", async (_case, path, content) => {
    const root = createConfiguredRepository({ [path]: content });
    const answer = await affectedBy(root, ["shared/src/other.ts"]);
    expect(answer.reason).toStartWith(`${path}: `);
    expect(answer.all).toBe(true);
  });

  test("a configuration that extends one of another name loads its setup files too", async () => {
    const root = createConfiguredRepository({
      "web/vitest.config.ts": 'export default { extends: "./base.ts", test: {} };\n',
      "web/base.ts": 'export default { test: { "globalSetup": "prepare.ts" } };\n',
    });
    expect((await affectedBy(root, ["web/matchers.ts"])).tests).toEqual(WEB_TESTS);
  });

  test.each([
    ["by a package's name", 'import type { Folder } from "shared/folder";\n'],
    ["by its path", 'export type { Folder } from "../shared/src/folder.ts";\n'],
  ])("a type-only import of a module %s loads nothing", async (_case, content) => {
    const root = createConfiguredRepository({ "tool/before.ts": content });
    expect((await affectedBy(root, ["shared/src/leaf.ts"])).tests).toEqual([]);
  });

  test("a test that imports vitest without a vitest configuration runs with the bun preload", async () => {
    const root = createConfiguredRepository({ "tool/cli.test.ts": 'import { test } from "vitest";\nvoid test;\n' });
    expect((await affectedBy(root, ["tool/before.ts"])).tests).toEqual(TOOL_TESTS);
  });
});

describe("a file whose valid syntax the grammar cannot read by itself", () => {
  const SETUP_FILE = 'import "./c.ts";\nvoid original<typeof import("./e.ts")>();\n';

  test("as vitest's setup file it does not make an unrelated change select every test", async () => {
    const root = createGraphRepository();
    writeRepositoryFile(root, "ts/vitest.setup.ts", SETUP_FILE);
    commitAll(root, "vitest setup");

    expect(await affectedBy(root, ["ts/a.ts"])).toEqual({ all: false, reason: null, tests: ["ts/a.test.ts"] });
    expect((await affectedBy(root, ["ts/e.ts"])).tests).toContain("ts/f.test.ts");
  });

  test("a change to it selects its affected tests, with a real syntax error beside the form it answers all", async () => {
    const root = createGraphRepository();
    const validContent = 'export type * from "./c.ts";\nexport const b = original<typeof import("./e.ts")>();\n';
    writeRepositoryFile(root, "ts/b.ts", validContent);
    expect(await affectedBy(root, ["ts/b.ts"])).toEqual({ all: false, reason: null, tests: ["ts/b.test.ts"] });

    writeRepositoryFile(root, "ts/b.ts", `${validContent}export const broken = (;\n`);
    const answer = await affectedBy(root, ["ts/b.ts"]);
    expect(answer.all).toBe(true);
    expect(answer.reason).toStartWith("ts/b.ts: ");
  });
});

describe("a Python src layout", () => {
  /** `tests/api` has a conftest.py of its own; `src/lib/tools` is a package whose `__init__.py` imports `registry`. */
  function createSourceLayoutRepository(): string {
    const root = createRepository();
    const files: Record<string, string> = {
      "src/lib/leaf.py": "LEAF = 1\n",
      "src/lib/shared.py": "SHARED = 1\n",
      "src/lib/database.py": "from lib import shared\n",
      "src/lib/client.py": "CLIENT = 1\n",
      "src/lib/registry.py": "REGISTRY = 1\n",
      "src/lib/tools/__init__.py": "from lib import registry\n",
      "src/lib/tools/hammer.py": "HAMMER = 1\n",
      "src/backend/routes.py": "from lib.leaf import LEAF\n",
      "tests/test_leaf.py": "import lib.leaf\n",
      "tests/test_routes.py": "from backend.routes import LEAF\n",
      "tests/test_other.py": "",
      "tests/unit/conftest.py": "from lib.database import shared\n",
      "tests/unit/test_beside.py": "",
      "tests/unit/deep/test_below.py": "",
      "tests/unit/api/conftest.py": "import lib.client\n",
      "tests/unit/api/test_api.py": "",
      "tests/test_hammer.py": "from lib.tools.hammer import HAMMER\n",
    };
    for (const [path, content] of Object.entries(files)) writeRepositoryFile(root, path, content);
    commitAll(root, "initial");
    return root;
  }

  const testsBelowUnit = ["tests/unit/api/conftest.py", "tests/unit/api/test_api.py", "tests/unit/conftest.py", "tests/unit/deep/test_below.py", "tests/unit/test_beside.py"];

  test.each([
    ["a module imported by its name below src/, directly and through another", "src/lib/leaf.py", ["tests/test_leaf.py", "tests/test_routes.py"]],
    ["a module only a conftest.py imports: the tests beside and below it", "src/lib/database.py", testsBelowUnit],
    ["a module a conftest.py reaches through another", "src/lib/shared.py", testsBelowUnit],
    ["a conftest.py further down: no test above it", "src/lib/client.py", ["tests/unit/api/conftest.py", "tests/unit/api/test_api.py"]],
    ["a module the __init__.py above an imported one imports", "src/lib/registry.py", ["tests/test_hammer.py"]],
  ])("%s", async (_case, changedPath, expectedTests) => {
    const answer = await affectedBy(createSourceLayoutRepository(), [changedPath]);
    expect(answer).toEqual({ all: false, reason: null, tests: expectedTests });
  });
});

describe("all", () => {
  test.each([
    ["a Markdown file inside a test folder", "ts/tests/notes.md"],
    ["a requirements .txt", "requirements.txt"],
    ["no file of the graph", "config.yaml.missing"],
    ["excluded by .repomapignore", "ts/ignored.ts"],
    ["no content on disk", "ts/gone.ts"],
    ["unknown language", "config.yaml"],
    ["Rust", "src/lib.rs"],
    ["__init__.py", "pkg/__init__.py"],
    ["conftest.py", "conftest.py"],
    ["parsed with errors", "ts/a.ts"],
  ])("%s", async (_case, changedPath) => {
    const root = createGraphRepository();
    unlinkSync(join(root, "ts/gone.ts"));
    writeRepositoryFile(root, "ts/a.ts", "export const a = (;\n");
    const answer = await affectedBy(root, [changedPath]);
    expect(answer.all).toBe(true);
    expect(answer.reason).toStartWith(`${changedPath}: `);
    expect(answer.tests).toEqual([]);
  });

  test("with several causes the first path in sorted order gives the reason", async () => {
    const answer = await affectedBy(createGraphRepository(), ["src/main.go", "config.yaml", "ts/a.ts"]);
    expect(answer.reason).toStartWith("config.yaml: ");
  });
});

describe("base", () => {
  test("gives changed, deleted and untracked paths", async () => {
    const root = createGraphRepository();
    const base = git(root, "rev-parse", "HEAD");
    expect(await affectedTests(root, { base }, { root: createTemporaryDirectory() })).toEqual({ all: false, reason: null, tests: [] });

    writeRepositoryFile(root, "ts/a.ts", "export const a = 2;\n");
    expect(await affectedTests(root, { base }, { root: createTemporaryDirectory() })).toEqual({ all: false, reason: null, tests: ["ts/a.test.ts"] });

    unlinkSync(join(root, "ts/gone.ts"));
    const deleted = await affectedTests(root, { base }, { root: createTemporaryDirectory() });
    expect(deleted.reason).toStartWith("ts/gone.ts: ");

    writeRepositoryFile(root, "new.ts", "export const n = 1;\n");
    const untracked = await affectedTests(root, { base }, { root: createTemporaryDirectory() });
    expect(untracked.reason).toStartWith("new.ts: ");
  });
});
