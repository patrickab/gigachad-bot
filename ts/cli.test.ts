import { afterEach, describe, expect, test } from "bun:test";
import { readdirSync } from "node:fs";
import { join } from "node:path";
import { repoStoreName } from "./git.ts";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "./module-map/test-support.ts";
import { readModuleMap } from "./module-map/index.ts";
import { readNote } from "./notes/read.ts";
import { renderNote } from "./notes/render.ts";
import { writeNote } from "./notes/write.ts";
import { readPage, writeOverview } from "./pages/page.ts";
import { renderPage } from "./pages/render.ts";

afterEach(cleanUpTestWorld);

const CLI_PATH = join(import.meta.dir, "cli.ts");

interface CommandRun { exitCode: number; stdout: string; stderr: string }

/** Run the command as a process with `args` in `cwd`, its store root set to `root`. */
function runCommand(args: readonly string[], cwd: string, root: string): CommandRun {
  const result = Bun.spawnSync(["bun", CLI_PATH, ...args], { cwd, env: { ...process.env, MEMORY_STORE_ROOT: root } });
  return { exitCode: result.exitCode, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

/** A committed repository with a root file and the folder `ts`, plus an empty store root. */
function createWorld(): { repository: string; root: string } {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  commitAll(repository, "initial");
  return { repository, root: createTemporaryDirectory() };
}

/** renderPage of `directory`, read with the store the command uses. */
async function expectedPage(repository: string, root: string, directory: string): Promise<string> {
  const store = await repoStoreName(repository);
  return renderPage(await readPage(repository, directory, { store, root }));
}

const NOTE_AUTHOR = { role: "coder", id: "c-1" };

/** Write a note on `path` against its content now. */
async function writeTestNote(repository: string, root: string, path: string): Promise<void> {
  const { contentHash } = await readNote(repository, path, { root });
  await writeNote({
    repositoryDir: repository,
    root,
    path,
    contentHash: contentHash!,
    author: NOTE_AUTHOR,
    summary: `The note of ${path}.`,
    description: "",
    consumes: [],
    provides: [],
  });
}

/** createWorld plus ts/b.ts importing ts/a.ts, both noted, then ts/a.ts changed: a stale, b check, README unexplored. */
async function createNotedWorld(): Promise<{ repository: string; root: string }> {
  const world = createWorld();
  writeRepositoryFile(world.repository, "ts/b.ts", '/** Beta module. */\nimport { a } from "./a.ts";\nexport const b = a;\n');
  commitAll(world.repository, "beta");
  await writeTestNote(world.repository, world.root, "ts/a.ts");
  await writeTestNote(world.repository, world.root, "ts/b.ts");
  writeRepositoryFile(world.repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 2;\n");
  return world;
}

/** renderNote of readNote of `path`, read with the store the command uses. */
async function expectedNote(repository: string, root: string, path: string): Promise<string> {
  return renderNote(await readNote(repository, path, { root }));
}

interface Case {
  name: string;
  run: () => Promise<{ result: CommandRun; expectedStdout: string; expectedExitCode: number; isStderrEmpty: boolean }>;
}

const cases: Case[] = [
  {
    name: "no directory: the root's page",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand([repository], createTemporaryDirectory(), root);
      return { result, expectedStdout: await expectedPage(repository, root, ""), expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "a directory: its page with the written overview",
    run: async () => {
      const { repository, root } = createWorld();
      const store = await repoStoreName(repository);
      const author = { role: "coder", id: "c-1" };
      await writeOverview({ repositoryDir: repository, store, root, directory: "ts", base: null, author, text: "The sources." });
      const result = runCommand([repository, "ts"], createTemporaryDirectory(), root);
      expect(result.stdout).toContain("The sources.");
      return { result, expectedStdout: await expectedPage(repository, root, "ts"), expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "no argument, cwd inside the repository: the same output as with the path",
    run: async () => {
      const { repository, root } = createWorld();
      const expectedStdout = runCommand([repository], createTemporaryDirectory(), root).stdout;
      return { result: runCommand([], join(repository, "ts"), root), expectedStdout, expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "unknown directory: exit 1",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand([repository, "missing"], repository, root);
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
  {
    name: "no git repository: exit 1",
    run: async () => {
      const directory = createTemporaryDirectory();
      const result = runCommand([directory], directory, createTemporaryDirectory());
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
  {
    name: "unknown flag: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      return { result: runCommand(["--help"], repository, root), expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "a third argument: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand([repository, "ts", "extra"], repository, root);
      return { result, expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "map: what readModuleMap answers",
    run: async () => {
      const { repository, root } = await createNotedWorld();
      const result = runCommand(["map", repository], createTemporaryDirectory(), root);
      return { result, expectedStdout: await readModuleMap(repository, { root }), expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "page: what the legacy form prints",
    run: async () => {
      const { repository, root } = createWorld();
      const expectedStdout = runCommand([repository, "ts"], createTemporaryDirectory(), root).stdout;
      const result = runCommand(["page", repository, "ts"], createTemporaryDirectory(), root);
      return { result, expectedStdout, expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "note with one argument inside the repository: the rendered note",
    run: async () => {
      const { repository, root } = await createNotedWorld();
      const result = runCommand(["note", "ts/b.ts"], repository, root);
      return { result, expectedStdout: await expectedNote(repository, root, "ts/b.ts"), expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "note with repository and path: the rendered note",
    run: async () => {
      const { repository, root } = await createNotedWorld();
      const result = runCommand(["note", repository, "ts/b.ts"], createTemporaryDirectory(), root);
      return { result, expectedStdout: await expectedNote(repository, root, "ts/b.ts"), expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "files: one line per file, grouped by state",
    run: async () => {
      const { repository, root } = await createNotedWorld();
      const result = runCommand(["files", repository], createTemporaryDirectory(), root);
      const expectedStdout = "stale ts/a.ts\ncheck ts/b.ts changed imports: ts/a.ts\nunexplored README.md\n";
      return { result, expectedStdout, expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "files --state: only that state",
    run: async () => {
      const { repository, root } = await createNotedWorld();
      const result = runCommand(["files", repository, "--state", "unexplored"], createTemporaryDirectory(), root);
      return { result, expectedStdout: "unexplored README.md\n", expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "note without a path: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      return { result: runCommand(["note"], repository, root), expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "files with an unknown state: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand(["files", "--state", "fresh"], repository, root);
      return { result, expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "a subcommand with an unknown flag: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      return { result: runCommand(["map", "--help"], repository, root), expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "note on a path outside the tree: exit 1",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand(["note", repository, "missing.ts"], createTemporaryDirectory(), root);
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
  {
    name: "a subcommand without a git repository: exit 1",
    run: async () => {
      const directory = createTemporaryDirectory();
      const result = runCommand(["files", directory], directory, createTemporaryDirectory());
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
];

describe("repo-map command", () => {
  for (const { name, run } of cases) {
    test(name, async () => {
      const { result, expectedStdout, expectedExitCode, isStderrEmpty } = await run();
      expect(result.exitCode).toBe(expectedExitCode);
      expect(result.stdout).toBe(expectedStdout);
      expect(result.stderr === "").toBe(isStderrEmpty);
    });
  }

  test("writes nothing to the store root", () => {
    const { repository, root } = createWorld();
    expect(runCommand([repository, "ts"], repository, root).exitCode).toBe(0);
    expect(readdirSync(root)).toEqual([]);
  });

  test("no subcommand writes to the store root", () => {
    const { repository, root } = createWorld();
    const subcommands = [["map"], ["page", "ts"], ["note", "ts/a.ts"], ["files"]];
    const exitCodes = subcommands.map(([name, ...args]) => runCommand([name!, repository, ...args], repository, root).exitCode);
    expect(exitCodes).toEqual([0, 0, 0, 0]);
    expect(readdirSync(root)).toEqual([]);
  });
});
