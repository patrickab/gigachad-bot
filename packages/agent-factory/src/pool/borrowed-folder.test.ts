/** Borrowing a prepared folder, on real temporary repositories: the lease of `withBorrowedFolder` and the `factory borrow` command. */
import { beforeEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { linkDependencies } from "../base/dependency-checkouts.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { assignAgentValues, caseDir, git, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { saveDeadTaskWork } from "../task/merge.ts";
import { withBorrowedFolder } from "./borrowed-folder.ts";
import { acquireSlot, lookPiSlots, type SlotOwner } from "./pi-slots.ts";

useCoreFixture();

const CLI = join(import.meta.dir, "..", "cli.ts");
const WAVE: SlotOwner = { kind: "wave", id: "w1" };
const head = (folder: string): string => git(folder, "rev-parse", "HEAD");
const ownerOf = async (folder: string) => (await lookPiSlots()).slots.find(({ slot }) => slot.dir === folder)?.owner;

/** A repository whose first commit holds `sub/`, and a later one on main: the first commit. */
function repoWithOlderCommit(): { repo: string; commit: string } {
  const repo = makeRepo();
  mkdirSync(join(repo, "sub"));
  writeFileSync(join(repo, "sub", "b.txt"), "b\n");
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "sub");
  const commit = head(repo);
  git(repo, "commit", "--quiet", "--allow-empty", "-m", "later");
  return { repo, commit };
}

describe("withBorrowedFolder", () => {
  test("the folder is at the commit and leased to the owner during the call, free after it", async () => {
    const { repo, commit } = repoWithOlderCommit();
    const during = await withBorrowedFolder({ repo, commit, owner: WAVE, saveDeadHolderWork: saveDeadTaskWork }, async (folder) => ({ folder, head: head(folder), owner: await ownerOf(folder) }));
    expect(during).toMatchObject({ head: commit, owner: WAVE });
    expect(await ownerOf(during.folder)).toBeNull();
  });

  test("a call that throws frees the folder and passes its error on", async () => {
    const { repo, commit } = repoWithOlderCommit();
    let borrowed = "";
    const failing = withBorrowedFolder({ repo, commit, owner: WAVE, saveDeadHolderWork: saveDeadTaskWork }, async (folder) => {
      borrowed = folder;
      throw new Error("boom");
    });
    await expect(failing).rejects.toThrow("boom");
    expect(await ownerOf(borrowed)).toBeNull();
  });

  test("with every pi-slot held it still starts, and its folder is gone afterwards", async () => {
    process.env.FACTORY_PI_SLOTS = "1";
    const { repo, commit } = repoWithOlderCommit();
    const holder = (await acquireSlot({ repo, checkout: { commit }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
    const borrowed = await withBorrowedFolder({ repo, commit, owner: WAVE, saveDeadHolderWork: saveDeadTaskWork }, async (folder) => folder);
    expect(borrowed).not.toBe(holder.slot.dir);
    expect(existsSync(borrowed)).toBe(false);
    await holder.release();
  });
});

describe("factory borrow", () => {
  // A suite would book every core, so the machine's real browsers count nothing.
  beforeEach(() => writeFileSync(join(process.env.PI_CODING_AGENT_DIR!, "factory", "machine.yaml"), "cores: 8\nreserved: 0\nsuiteCores: 8\n"));

  /** Runs `factory borrow -- sh -c <script>` in `cwd`. */
  async function borrow(cwd: string, script: string): Promise<{ exitCode: number; stdout: string; stderr: string }> {
    const { FACTORY_SLOT_HELD: _held, ...env } = process.env;
    const child = Bun.spawn(["bun", CLI, "borrow", "--", "sh", "-c", script], { cwd, env, stdout: "pipe", stderr: "pipe" });
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
    return { exitCode, stdout, stderr };
  }

  /** A detached worktree at `commit`, as a reading role's folder is. */
  function readingWorktree(repo: string, commit: string): string {
    const worktree = join(caseDir, "reading");
    git(repo, "worktree", "add", "--quiet", "--detach", worktree, commit);
    return worktree;
  }

  const owners: [string, Record<string, string>, SlotOwner][] = [
    ["a wave's reviewer", { FACTORY_REVIEW_WAVE: "w1" }, WAVE],
    ["an orchestrator", { FACTORY_ORCHESTRATOR_PLAN: "p1", FACTORY_ORCHESTRATOR_WAVE: "w1" }, WAVE],
    ["a workspace's reviewer", { FACTORY_REVIEW_WORKSPACE: "ws1" }, { kind: "workspace", id: "ws1" }],
    ["an architect", { FACTORY_ARCHITECT_PLAN: "p1" }, { kind: "plan", id: "p1" }],
    ["a scout", { FACTORY_SCOUT_ID: "s1", FACTORY_SCOUT_MAP_STORE: "p1" }, { kind: "scout", id: "s1" }],
  ];
  for (const [caller, values, owner] of owners) {
    test(`${caller} borrows for the ${owner.kind} it works for`, async () => {
      const { repo, commit } = repoWithOlderCommit();
      const undo = assignAgentValues(values);
      const states = join(process.env.PI_CODING_AGENT_DIR!, "factory", "pi-slots");
      const { stdout } = await borrow(readingWorktree(repo, commit), `cat ${states}/*/slot.json`);
      undo();
      expect(JSON.parse(stdout).owner).toEqual(owner);
    });
  }

  test("runs the command in another folder at the same commit, relative directory and links, holding its cores; its exit code passes", async () => {
    const { repo, commit } = repoWithOlderCommit();
    const library = makeRepo(false, "library");
    const worktree = readingWorktree(repo, commit);
    await linkDependencies(worktree, "team/plan-1", [{ repo: library, commit: head(library) }]);
    const undo = assignAgentValues({ FACTORY_REVIEW_WAVE: "w1" });
    const run = await borrow(join(worktree, "sub"), "/bin/pwd; git rev-parse HEAD; echo $FACTORY_SLOT_HELD; realpath ../.deps/library; exit 7");
    undo();
    const [folder, commitThere, held, link] = run.stdout.trim().split("\n");
    const [{ slot, owner }] = (await lookPiSlots()).slots as [Awaited<ReturnType<typeof lookPiSlots>>["slots"][number]];
    expect({ exitCode: run.exitCode, folder, commitThere, held, link, owner }).toEqual({
      exitCode: 7,
      folder: join(slot.dir, "sub"),
      commitThere: commit,
      held: "1",
      link: realpathSync(join(worktree, ".deps", "library")),
      owner: null,
    });
    expect(slot.dir).not.toBe(worktree);
  });

  test("the command leaves one command fact of use probe with its booking", async () => {
    const { repo, commit } = repoWithOlderCommit();
    const undo = assignAgentValues({ FACTORY_REVIEW_WAVE: "w1" });
    await borrow(readingWorktree(repo, commit), "exit 5");
    undo();
    const { commands } = await readRunFacts("all");
    expect(commands).toMatchObject([{ use: "probe", command: "sh -c", exit: 5, booking: { cores: expect.any(Number) } }]);
  });

  test("outside a factory agent it is refused, naming factory slot, and borrows nothing", async () => {
    const { repo, commit } = repoWithOlderCommit();
    delete process.env.FACTORY_PI_SLOT_ASSIGNMENT;
    const run = await borrow(readingWorktree(repo, commit), "echo ran");
    expect({ failed: run.exitCode !== 0, stdout: run.stdout }).toEqual({ failed: true, stdout: "" });
    expect(run.stderr).toContain("factory slot -- ");
    expect((await lookPiSlots()).slots).toEqual([]);
  });
});
