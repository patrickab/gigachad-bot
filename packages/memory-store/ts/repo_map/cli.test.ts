import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "./module-map/test-support.ts";
import {
  MAX_WRITER_INSTRUCTIONS_CHARACTERS,
  NOTE_WRITER_GUIDANCE,
  WRITER_INSTRUCTIONS_FILE_NAME,
  readWriterGuidance,
} from "./notes/guidance.ts";
import { resolveStore } from "./store.ts";

afterEach(cleanUpTestWorld);

const CLI_PATH = join(import.meta.dir, "cli.ts");

/** Write the repository's writer instructions into its store under `root`. */
async function writeInstructions(repository: string, root: string, instructions: string): Promise<void> {
  const { directory } = await resolveStore(repository, { root });
  mkdirSync(directory, { recursive: true });
  writeFileSync(join(directory, WRITER_INSTRUCTIONS_FILE_NAME), instructions);
}

interface CommandRun { exitCode: number; stdout: string; stderr: string }

/** Run the command as a process with `args` in `cwd`, its store root set to `root`. */
function runCommand(args: readonly string[], cwd: string, root: string): CommandRun {
  const result = Bun.spawnSync(["bun", CLI_PATH, ...args], { cwd, env: { ...process.env, MEMORY_STORE_ROOT: root } });
  return { exitCode: result.exitCode ?? -1, stdout: result.stdout.toString(), stderr: result.stderr.toString() };
}

/** A committed repository with a root file and the folder `ts`, plus an empty store root. */
function createWorld(): { repository: string; root: string } {
  const repository = createRepository();
  writeRepositoryFile(repository, "README.md", "# Readme\n");
  writeRepositoryFile(repository, "ts/a.ts", "/** Alpha module. */\nexport const a = 1;\n");
  commitAll(repository, "initial");
  return { repository, root: createTemporaryDirectory() };
}

interface Case {
  name: string;
  run: () => Promise<{ result: CommandRun; expectedStdout: string; expectedExitCode: number; isStderrEmpty: boolean }>;
}

const cases: Case[] = [
  {
    name: "a directory outside a git checkout: exit 1",
    run: async () => {
      const directory = createTemporaryDirectory();
      const result = runCommand([directory], directory, createTemporaryDirectory());
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
  {
    name: "guidance without instructions: the writer rules alone",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand(["guidance", repository], createTemporaryDirectory(), root);
      return { result, expectedStdout: `${NOTE_WRITER_GUIDANCE}\n`, expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "guidance with instructions: the writer rules, then the repository's instructions",
    run: async () => {
      const { repository, root } = createWorld();
      await writeInstructions(repository, root, "Stress the wire format.\n");
      const result = runCommand(["guidance"], repository, root);
      expect(result.stdout.startsWith(NOTE_WRITER_GUIDANCE)).toBe(true);
      expect(result.stdout).toContain("Stress the wire format.");
      return { result, expectedStdout: `${await readWriterGuidance(repository, { root })}\n`, expectedExitCode: 0, isStderrEmpty: true };
    },
  },
  {
    name: "guidance with instructions over the limit: exit 1",
    run: async () => {
      const { repository, root } = createWorld();
      await writeInstructions(repository, root, "x".repeat(MAX_WRITER_INSTRUCTIONS_CHARACTERS + 1));
      const result = runCommand(["guidance", repository], repository, root);
      expect(result.stderr).toStartWith("repo-map: ");
      return { result, expectedStdout: "", expectedExitCode: 1, isStderrEmpty: false };
    },
  },
  {
    name: "guidance with a flag: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      return { result: runCommand(["guidance", "--help"], repository, root), expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
  {
    name: "guidance with a second argument: exit 2",
    run: async () => {
      const { repository, root } = createWorld();
      const result = runCommand(["guidance", repository, "ts"], repository, root);
      return { result, expectedStdout: "", expectedExitCode: 2, isStderrEmpty: false };
    },
  },
];

/** Every path under the store root, sorted. */
function storeRootFiles(root: string): string[] {
  return readdirSync(root, { recursive: true }).map(String).sort();
}

/** The store root's paths when a read left only the checkout record of the repository's store. */
function onlyCheckoutRecord(repository: string): string[] {
  const storeName = basename(repository);
  return [storeName, join(storeName, ".repo-map-checkout.json")];
}

describe("repo-map command", () => {
  for (const { name, run } of cases) {
    test(name, async () => {
      const { result, expectedStdout, expectedExitCode, isStderrEmpty } = await run();
      expect(result.exitCode).toBe(expectedExitCode);
      expect(result.stdout).toBe(expectedStdout);
      expect(result.stderr === "").toBe(isStderrEmpty);
    });
  }

  test("guidance writes nothing to the store root but the checkout record", () => {
    const { repository, root } = createWorld();
    expect(runCommand(["guidance", repository], repository, root).exitCode).toBe(0);
    expect(storeRootFiles(root)).toEqual(onlyCheckoutRecord(repository));
  });

  test.each(["map", "page", "note", "files", "visualize"])("%s is no subcommand: it fails as an unknown repository and prints nothing", (formerSubcommand) => {
    const { repository, root } = createWorld();

    const result = runCommand([formerSubcommand, "--no-open"], repository, root);

    expect(result.exitCode).toBe(1);
    expect(result.stdout).toBe("");
    expect(result.stderr).toStartWith("repo-map: ");
    expect(result.stderr).toContain(`"${formerSubcommand}" is no known repository`);
  });
});

describe("a checkout holding a left-over .repo-map/", () => {
  test("init is no subcommand: `repo-map init` fails as an unknown repository and creates no .repo-map/ and no AGENTS.md", () => {
    const { repository, root } = createWorld();

    const result = runCommand(["init"], repository, root);

    expect(result.exitCode).toBe(1);
    expect(existsSync(join(repository, ".repo-map"))).toBe(false);
    expect(existsSync(join(repository, "AGENTS.md"))).toBe(false);
  });
});
