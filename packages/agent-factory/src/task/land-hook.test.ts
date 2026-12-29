/** The land hook against throwaway repos: its environment, its once-per-landing start, and the push of a landed target. */
import { describe, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseFactoryYaml, type FactoryConfig } from "../base/config.ts";
import { until } from "../base/base-test-kit.ts";
import { runCommand } from "../base/run.ts";
import { isAfterMergeOwed, runAfterMerge } from "./after-merge.ts";
import { bringUpstreamIn, gatesOnMerge, refreshTarget } from "./upstream.ts";
import { landHookEnv, landHooksDir, landHooksOf, pushLanded, startLandHook, type LandHook } from "./land-hook.ts";
import type { GateRequirement } from "./merge.ts";
import { taskMergeGates } from "./ops.ts";

const landing = { repo: "/repos/app", branch: "main", commit: "abc123", origin: "session-1", commands: [["deploy.sh"]], pushError: null };
const landingEnv = { FACTORY_REPO: "/repos/app", FACTORY_BRANCH: "main", FACTORY_COMMIT: "abc123" };

describe("landHookEnv", () => {
  test.each([
    ["a plan's landing names its plan store", "app/release", { ...landingEnv, FACTORY_PLAN: "app/release" }],
    ["a task's merge sets no FACTORY_PLAN", null, landingEnv],
  ])("%s", (_case, plan, env) => {
    expect(landHookEnv({ ...landing, plan })).toEqual(env);
  });
});

describe("startLandHook", () => {
  test("a second start of the same (repo, branch, commit) declares and runs nothing more", async () => {
    const repo = realpathSync(mkdtempSync(join(tmpdir(), "factory-land-hook-test-")));
    const ranLog = join(repo, "ran.log");
    const origin = `session-${crypto.randomUUID()}`;
    const hook: LandHook = { repo, branch: "main", commit: "f".repeat(40), plan: null, origin, commands: [["sh", "-c", `echo ran >> ${ranLog}`]], pushError: null };
    await Promise.all([startLandHook(hook, process.env), startLandHook(hook, process.env)]);
    await until(async () => (await landHooksOf(origin)).ended.length > 0);
    await startLandHook(hook, process.env);

    const declarationsOfRepo = readdirSync(landHooksDir())
      .filter((name) => name.endsWith(".json"))
      .filter((name) => (JSON.parse(readFileSync(join(landHooksDir(), name), "utf8")) as LandHook).repo === repo);
    expect(declarationsOfRepo).toHaveLength(1);
    expect(readFileSync(ranLog, "utf8")).toBe("ran\n");
  });
});

describe("pushLanded", () => {
  type Remote = "tracked" | "untracked" | "refusing";
  const run = (cwd: string, ...args: string[]) => execFileSync("git", args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] }).trim();

  const loneTaskGates = (config: FactoryConfig): GateRequirement => taskMergeGates(config, {}, false);
  const changeGates = (list: string[][]): GateRequirement => ({ kind: "change", list, ownTests: false, roundGates: [] });
  const PUSHING = parseFactoryYaml("push: true\n");

  const commitEmpty = (repo: string, message: string) => run(repo, "-c", "user.name=test", "-c", "user.email=test@example.com", "commit", "--quiet", "--allow-empty", "-m", message);

  /** A repo whose `main` landed one commit beyond its bare remote's `main`. */
  function landedRepo(remoteKind: Remote): { repo: string; remote: string; pushedBefore: string; commit: string } {
    const root = realpathSync(mkdtempSync(join(tmpdir(), "factory-push-test-")));
    const repo = join(root, "repo");
    const remote = join(root, "remote.git");
    run(root, "init", "--quiet", "--bare", "-b", "main", remote);
    if (remoteKind === "refusing") writeFileSync(join(remote, "hooks", "pre-receive"), "#!/bin/sh\necho 'protected branch' >&2\nexit 1\n", { mode: 0o755 });
    run(root, "init", "--quiet", "-b", "main", repo);
    commitEmpty(repo, "init");
    run(repo, "remote", "add", "origin", remote);
    const pushedBefore = run(repo, "rev-parse", "main");
    // The hook refuses every push, so the refusing remote gets its first commit by hand.
    run(remote, "fetch", "--quiet", repo, "main:main");
    run(repo, "fetch", "--quiet", "origin");
    if (remoteKind !== "untracked") run(repo, "branch", "--quiet", "--set-upstream-to=origin/main", "main");
    commitEmpty(repo, "landed");
    return { repo, remote, pushedBefore, commit: run(repo, "rev-parse", "main") };
  }

  test("a commit made on the target after the landing is not pushed with it", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    commitEmpty(repo, "made after the landing");

    const push = await pushLanded(repo, "main", commit, PUSHING, loneTaskGates(PUSHING));

    expect(push?.error).toBeNull();
    expect(run(remote, "rev-parse", "main")).toBe(commit);
  });

  test("a landing whose commit a later landing's push took along counts as pushed", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    commitEmpty(repo, "a later landing");
    const laterCommit = run(repo, "rev-parse", "main");
    await pushLanded(repo, "main", laterCommit, PUSHING, loneTaskGates(PUSHING));

    const push = await pushLanded(repo, "main", commit, PUSHING, loneTaskGates(PUSHING));

    expect(push?.error).toBeNull();
    expect(run(remote, "rev-parse", "main")).toBe(laterCommit);
  });

  /** Another host's landing on `remote`: a commit of `file` from a clone of its own. */
  function landElsewhere(remote: string, file: string): string {
    const other = realpathSync(mkdtempSync(join(tmpdir(), "factory-other-host-")));
    run(other, "clone", "--quiet", remote, ".");
    writeFileSync(join(other, file), "theirs\n");
    run(other, "add", file);
    commitEmpty(other, "landed elsewhere");
    run(other, "push", "--quiet", "origin", "main");
    return run(other, "rev-parse", "main");
  }

  test("a push that another host's landing beat takes that landing in and pushes both", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    const theirs = landElsewhere(remote, "theirs.txt");

    const push = await pushLanded(repo, "main", commit, PUSHING, loneTaskGates(PUSHING));

    expect(push?.error).toBeNull();
    const pushed = run(remote, "rev-parse", "main");
    expect(run(repo, "rev-parse", "main")).toBe(pushed);
    expect(run(repo, "rev-parse", `${pushed}^1`, `${pushed}^2`).split("\n")).toEqual([commit, theirs]);
    expect(readFileSync(join(repo, "theirs.txt"), "utf8")).toBe("theirs\n");
  });

  test("two landings that pass alone and fail together are not pushed, nor kept on the branch", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    const theirs = landElsewhere(remote, "theirs.txt");
    const config = parseFactoryYaml("push: true\ngates:\n  - [sh, -c, 'test ! -e theirs.txt']\n");

    const push = await pushLanded(repo, "main", commit, config, loneTaskGates(config));

    expect(push?.error).toContain("fails on both landings together");
    expect(run(remote, "rev-parse", "main")).toBe(theirs);
    expect(run(repo, "rev-parse", "main")).toBe(commit);
  });

  describe("after a landing whose checks refused its push", () => {
    const NO_GATES: GateRequirement = { kind: "none" };

    function landFile(repo: string, file: string): string {
      writeFileSync(join(repo, file), "ours\n");
      run(repo, "add", file);
      commitEmpty(repo, `landed ${file}`);
      return run(repo, "rev-parse", "main");
    }

    const mergeUpstreamByHand = (repo: string) => run(repo, "-c", "user.name=test", "-c", "user.email=test@example.com", "merge", "--quiet", "--no-edit", "origin/main");

    /** A pushing config whose one gate is `script`. */
    const gatedBy = (script: string) => parseFactoryYaml(`push: true\ngates:\n  - ${JSON.stringify(["sh", "-c", script])}\n`);

    /** `main` holds a landing that fails beside `theirs.txt` of another host until `repair.txt` is there. */
    async function refusedLanding() {
      const { repo, remote, commit } = landedRepo("tracked");
      const theirs = landElsewhere(remote, "theirs.txt");
      const ranLog = join(repo, "..", "gates.log");
      const gate = `echo ran >> ${ranLog}; test ! -e theirs.txt || test -e repair.txt`;
      const config = gatedBy(gate);
      const push = await pushLanded(repo, "main", commit, config, loneTaskGates(config));
      expect(push?.error).toContain("fails on both landings together");
      return { repo, remote, commit, theirs, config, gateRuns: () => readFileSync(ranLog, "utf8").trim().split("\n").length };
    }

    test.each([
      ["that merges the other host's landing in", () => {}],
      ["on a branch that holds the other host's landing", mergeUpstreamByHand],
    ])("a landing without gates %s does not push the refused commit", async (_case, prepare) => {
      const { repo, remote, commit, theirs, config } = await refusedLanding();
      prepare(repo);
      const later = landFile(repo, "later.txt");

      const push = await pushLanded(repo, "main", later, config, NO_GATES);

      expect(run(remote, "rev-parse", "main")).toBe(theirs);
      expect(push?.error).toContain(commit.slice(0, 7));
      expect(push?.error).toContain("test -e repair.txt");
    });

    test("a landing that repairs the fault frees the branch", async () => {
      const { repo, remote, commit, config, gateRuns } = await refusedLanding();
      const runsOfRefused = gateRuns();

      const repair = await pushLanded(repo, "main", landFile(repo, "repair.txt"), config, NO_GATES);

      expect(repair?.error).toBeNull();
      expect(run(remote, "merge-base", commit, "main")).toBe(commit);
      const runsOfRepair = gateRuns();
      expect(runsOfRepair).toBe(runsOfRefused + 1);

      const further = landFile(repo, "further.txt");
      await pushLanded(repo, "main", further, config, NO_GATES);
      expect(run(remote, "rev-parse", "main")).toBe(further);
      expect(gateRuns()).toBe(runsOfRepair);
    });

    test.each([
      ["is pushed when they pass", "true", true],
      ["is refused when they fail", "false", false],
    ])("once the refused landing's gate is replaced, a landing runs the current gates and %s", async (_case, result, isPushed) => {
      const { repo, remote, theirs } = await refusedLanding();
      const ranLog = join(repo, "..", "current-gates.log");
      const later = landFile(repo, "later.txt");

      await pushLanded(repo, "main", later, gatedBy(`echo ran >> ${ranLog}; ${result}`), NO_GATES);

      expect(readFileSync(ranLog, "utf8")).toContain("ran");
      expect(run(remote, "rev-parse", "main") === theirs).toBe(!isPushed);
    });

    test("a refused commit that was pushed by hand is not checked again", async () => {
      const { repo, remote, config, gateRuns } = await refusedLanding();
      const runsOfRefused = gateRuns();
      mergeUpstreamByHand(repo);
      // By path, so that the tracking ref does not follow: as pushed from another host.
      run(repo, "push", "--quiet", remote, "main");
      const later = landFile(repo, "later.txt");

      await pushLanded(repo, "main", later, config, NO_GATES);

      expect(run(remote, "rev-parse", "main")).toBe(later);
      expect(gateRuns()).toBe(runsOfRefused);
    });

    test("a landing that git refused is not checked again", async () => {
      const { repo, remote, commit } = landedRepo("refusing");
      const config = gatedBy("false");
      expect((await pushLanded(repo, "main", commit, config, loneTaskGates(config)))?.error).not.toBeNull();
      rmSync(join(remote, "hooks", "pre-receive"));
      const later = landFile(repo, "later.txt");

      const push = await pushLanded(repo, "main", later, config, NO_GATES);

      expect(push?.error).toBeNull();
      expect(run(remote, "rev-parse", "main")).toBe(later);
    });
  });

  test.each([
    ["is not pushed when a command of `gates` fails on both landings together", "test ! -e theirs.txt", false],
    ["is pushed when all its checks pass on both landings together", "test -e theirs.txt", true],
  ])("with gates_at_task_merge: false a lone task's landing %s", async (_case, gate, isPushed) => {
    const { repo, remote, commit } = landedRepo("tracked");
    const theirs = landElsewhere(remote, "theirs.txt");
    const config = parseFactoryYaml(`push: true\ngates_at_task_merge: false\ngates:\n  - [sh, -c, '${gate}']\ntask_gates: [["true"]]\n`);

    const push = await pushLanded(repo, "main", commit, config, loneTaskGates(config));

    expect(push?.error === null).toBe(isPushed);
    const pushed = run(remote, "rev-parse", "main");
    expect(pushed === theirs).toBe(!isPushed);
    expect(run(repo, "rev-parse", "main")).toBe(isPushed ? pushed : commit);
  });

  test("a landing is still pushed when a catch-up brings the other host's in while the gates run", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    const theirs = landElsewhere(remote, "theirs.txt");
    // The first gate run waits for the catch-up, a second later: in the same second both merges would be one commit.
    const caughtUp = join(repo, "..", "caught-up");
    const catchUp = `sleep 1.1; touch ${caughtUp}; bun ${join(import.meta.dirname, "upstream-runner.ts")} ${repo} main`;
    const gate = `test -e ${caughtUp} || { ${catchUp}; }`;

    const push = await pushLanded(repo, "main", commit, PUSHING, changeGates([["sh", "-c", gate]]));

    expect(push?.error).toBeNull();
    const pushed = run(remote, "rev-parse", "main");
    expect(run(repo, "rev-parse", "main")).toBe(pushed);
    expect(run(repo, "rev-parse", `${pushed}^1`, `${pushed}^2`).split("\n")).toEqual([commit, theirs]);
  });

  test("a catch-up does not move the branch to two landings that fail together", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    landElsewhere(remote, "theirs.txt");
    const config = parseFactoryYaml("push: true\ngates:\n  - [sh, -c, 'test ! -e theirs.txt']\n");

    const { problem } = await bringUpstreamIn(repo, "main", config, gatesOnMerge(repo, config, changeGates(config.gates)));

    expect(problem).toContain("fails on both landings together");
    expect(run(repo, "rev-parse", "main")).toBe(commit);
  });

  test("two landings that failed together are tested again only once either side changed", async () => {
    const { repo, remote } = landedRepo("tracked");
    landElsewhere(remote, "theirs.txt");
    const ranLog = join(repo, "..", "gates.log");
    // Fails on both runs of a gate, the rerun included.
    const gate = [["sh", "-c", `git rev-parse 'HEAD^{tree}' >> ${ranLog}; exit 1`]];
    const catchUp = () => bringUpstreamIn(repo, "main", PUSHING, gatesOnMerge(repo, PUSHING, changeGates(gate)));
    const testedMerges = () => new Set(readFileSync(ranLog, "utf8").trim().split("\n")).size;
    const runs = () => readFileSync(ranLog, "utf8").trim().split("\n").length;

    await catchUp();
    const runsOfFirst = runs();
    const { problem } = await catchUp();
    expect(problem).toContain("not tested again until either side changes");
    expect(runs()).toBe(runsOfFirst);

    landElsewhere(remote, "more.txt");
    await catchUp();
    expect(testedMerges()).toBe(2);
  });

  test("a merge's look at the upstream leaves a branch with commits of its own where it is", async () => {
    const { repo, remote, commit } = landedRepo("tracked");
    landElsewhere(remote, "theirs.txt");
    const logged: string[] = [];

    await refreshTarget(repo, "main", PUSHING, (text) => logged.push(text))();

    expect(run(repo, "rev-parse", "main")).toBe(commit);
    expect(logged).toHaveLength(1);
  });

  test("an install that succeeds does not clear what an overlapping one owes", async () => {
    const { repo } = landedRepo("tracked");
    const checkout = { primary: repo, gitDir: join(repo, ".git") };
    const config = (command: string) => parseFactoryYaml(`hooks:\n  after_merge:\n    - [sh, -c, '${command}']\n`);

    const [passing, failing] = await Promise.all([
      runAfterMerge(runCommand, checkout, config("sleep 0.3")),
      runAfterMerge(runCommand, checkout, config("exit 1")),
    ]);

    expect([passing.failure, failing.failure === null]).toEqual([null, false]);
    expect(isAfterMergeOwed(checkout.gitDir)).toBe(true);
  });

  test("an install that failed after another host's landing came in runs again at the next look", async () => {
    const { repo, remote } = landedRepo("tracked");
    landElsewhere(remote, "bun.lock");
    const installed = join(repo, "..", "installed");
    const config = (command: string) => parseFactoryYaml(`push: true\nhooks:\n  after_merge:\n    - [sh, -c, '${command}']\n`);

    const bringIn = (command: string) => bringUpstreamIn(repo, "main", config(command), gatesOnMerge(repo, config(command), changeGates([])));
    const failed = await bringIn("exit 1");
    const repeated = await bringIn(`echo ran >> ${installed}`);
    const settled = await bringIn(`echo ran >> ${installed}`);

    expect(failed.problem).toContain("after_merge failed");
    expect([repeated.problem, settled.problem]).toEqual([null, null]);
    expect(readFileSync(installed, "utf8")).toBe("ran\n");
  });

  test("a push that conflicts with another host's landing changes nothing and names the file", async () => {
    const { repo, remote } = landedRepo("tracked");
    writeFileSync(join(repo, "same.txt"), "ours\n");
    run(repo, "add", "same.txt");
    commitEmpty(repo, "ours");
    const commit = run(repo, "rev-parse", "main");
    const theirs = landElsewhere(remote, "same.txt");

    const push = await pushLanded(repo, "main", commit, PUSHING, loneTaskGates(PUSHING));

    expect(push?.error).toContain("conflict in same.txt");
    expect(run(repo, "rev-parse", "main")).toBe(commit);
    expect(run(remote, "rev-parse", "main")).toBe(theirs);
  });

  test.each([
    ["pushes the landed target to its upstream", "tracked", "push: true", "landed", false],
    ["skips a target that tracks no upstream", "untracked", "push: true", "before", false],
    ["reports a refused push and still runs after_land", "refusing", "push: true", "before", true],
    ["pushes nothing with push: false", "tracked", "push: false", "before", false],
  ] as const)("%s", async (_case, remoteKind, pushKey, remoteHolds, isPushRefused) => {
    const { repo, remote, pushedBefore, commit } = landedRepo(remoteKind);
    const ranLog = join(repo, "..", "ran.log");
    const config = parseFactoryYaml(`${pushKey}\nhooks:\n  after_land:\n    - [sh, -c, 'echo ran >> ${ranLog}']\n`);
    const origin = `session-${crypto.randomUUID()}`;

    const push = await pushLanded(repo, "main", commit, config, loneTaskGates(config));
    await startLandHook({ repo, branch: "main", commit, plan: null, origin, commands: config.hooks.after_land, pushError: push?.error ?? null }, process.env);
    await until(async () => (await landHooksOf(origin)).ended.length > 0);

    const [ended] = (await landHooksOf(origin)).ended;
    expect(run(remote, "rev-parse", "main")).toBe(remoteHolds === "landed" ? commit : pushedBefore);
    expect(push === null).toBe(!config.push);
    expect(ended.pushError !== null).toBe(isPushRefused);
    expect(readFileSync(ranLog, "utf8")).toBe("ran\n");
  });
});
