/** `merge`: its turn in the queue, its attempts and how it leaves, on real temporary repositories. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { merge, MERGE_ATTEMPTS } from "../src/index.ts";
import { commands, git, Merges, Repository, until, type Request } from "./repository-kit.ts";

let repository: Repository;
let merges: Merges;

beforeEach(() => {
  repository = new Repository({ "a.txt": "a\n" });
  merges = new Merges(repository);
});

afterEach(() => repository.remove());

const tip = (branch = "main") => git(repository.primary, "rev-parse", branch);

/** The checks of `request`, running `during` on each run: what happens while they run. */
function whileChecking(request: Request, during: () => void, failing = false): Request {
  return {
    ...request,
    checks: {
      sharing: null,
      run: async (subject) => {
        const run = await merges.runChecks(request.cwd, subject);
        during();
        return failing ? { failing: { argv: ["false"], killed: false } } : run;
      },
    },
  };
}

/** Commits a new file into `checkout`, each call another one. */
let arrivals = 0;
const commitArrives = (checkout: string) => repository.commit(checkout, { [`late-${(arrivals += 1)}.txt`]: "late\n" });

describe("the turn", () => {
  test("goes to the merges of a target first come first served, one at a time", async () => {
    const results = await merges.runQueued(["one", "two", "three"].map((name) => merges.request(name, { [`${name}.txt`]: name })));

    expect(results.map((result) => result.kind)).toEqual(["landed", "landed", "landed"]);
    expect(repository.subjects()).toEqual(["one", "two", "three"]);
    expect([await repository.queue().look(), await repository.queue().isHeld(1)]).toEqual([[], false]);
  });

  test("of one target is not waited for by a merge into another", async () => {
    git(repository.primary, "branch", "release/next");
    await repository.queue().holdFree();

    const result = await merge(merges.request("one", { "one.txt": "1" }, "release/next"));

    expect(result.kind).toBe("landed");
    expect(repository.subjects("release/next")).toEqual(["one"]);
  });

  test("is not taken by a merge that skips the queue", async () => {
    await repository.queue().holdFree();

    const result = await merge({ ...merges.request("one", { "one.txt": "1" }), checks: null, skipsQueue: true });

    expect(result.kind).toBe("landed");
    expect(repository.subjects()).toEqual(["one"]);
  });

  test.each([
    ["a stop", { stop: () => true }, { kind: "cancelled" }],
    ["a killed wait", { exec: async (argv, options) => ({ ...(await commands.exec(argv, options)), killed: argv[0] === "sleep" }) }, { kind: "cancelled" }],
    ["whileWaiting", { whileWaiting: async () => "conflict", exec: (argv, options) => commands.exec(argv[0] === "sleep" ? ["true"] : argv, options) }, { kind: "stopped", stop: "conflict" }],
  ] satisfies [string, Partial<Request>, object][])("is given up on %s while waiting, which leaves the queue", async (_name, overrides, expected) => {
    await repository.queue().holdFree();
    const before = tip();

    const result = await merge({ ...merges.request("one", { "one.txt": "1" }), ...overrides });

    expect(result).toEqual(expected as typeof result);
    expect(await repository.queue().look()).toEqual([]);
    expect(tip()).toBe(before);
  });

  test("is freed by a throwing beforeMove, which moves nothing", async () => {
    const before = tip();
    const request = merges.request("one", { "one.txt": "1" });

    const merging = merge({ ...request, beforeMove: () => { throw new Error("not ready"); } });

    await expect(merging).rejects.toThrow("not ready");
    expect(tip()).toBe(before);
    expect(await repository.queue().isHeld(1)).toBe(false);
  });

  test("is still held while landed runs", async () => {
    const release = Promise.withResolvers<void>();
    let landedOn = "";
    const merging = merge({ ...merges.request("one", { "one.txt": "1" }), landed: async (landing) => { landedOn = landing.commit; await release.promise; } });

    await until(() => landedOn !== "");
    expect(await repository.queue().isHeld(1)).toBe(true);
    release.resolve();
    await merging;
  });
});

describe("checks", () => {
  test.each([
    ["a merge without checks", { checks: null }],
    ["a proven candidate", {}],
  ])("do not run for %s", async (_name, overrides) => {
    const request = merges.request("one", { "one.txt": "1" });
    const prepare: Request["prepare"] = async (attempt) => {
      const prepared = await request.prepare(attempt);
      return prepared.kind === "ready" ? { kind: "ready", candidate: { ...prepared.candidate, isProven: true } } : prepared;
    };

    const result = await merge({ ...request, ...overrides, ...(!("checks" in overrides) && { prepare }) });

    expect(result.kind).toBe("landed");
    expect(merges.runs).toEqual([]);
  });

  test("that fail refuse the merge", async () => {
    const before = tip();

    const result = await merge(merges.request("bad", { "bad.txt": "x" }));

    expect(result).toEqual({ kind: "checks_failed", run: { failing: { argv: ["test", "!", "-f", "bad.txt"], killed: false } } });
    expect(tip()).toBe(before);
  });

  test("cut short by a cancel, after which exec answers killed, still refuse the merge", async () => {
    let isCancelled = false;
    const run = { failing: { argv: ["gate"], killed: true } };

    const result = await merge({
      ...merges.request("one", { "one.txt": "1" }),
      exec: async (argv, options) => ({ ...(await commands.exec(argv, options)), killed: isCancelled }),
      checks: { sharing: null, run: async () => { isCancelled = true; return run; } },
    });

    expect(result).toEqual({ kind: "checks_failed", run });
  });
});

describe("a branch that moves during a merge", () => {
  test.each(["the target", "the merged branch"])("%s, during the checks: prepared and checked again, then lands", async (moved) => {
    const request = merges.request("one", { "one.txt": "1" });
    const checkout = moved === "the target" ? repository.primary : request.cwd;
    let isMoved = false;

    const result = await merge(whileChecking(request, () => { if (!isMoved) commitArrives(checkout); isMoved = true; }));

    expect(result.kind).toBe("landed");
    expect(merges.runs).toHaveLength(2);
    expect(merges.runs[1]).toContain("late-");
    expect(git(repository.primary, "ls-files")).toContain("late-");
  });

  test("the target, during every attempt: target_moved, the merge not landed", async () => {
    const result = await merge(whileChecking(merges.request("one", { "one.txt": "1" }), () => commitArrives(repository.primary)));

    expect(result.kind).toBe("target_moved");
    expect(merges.runs).toHaveLength(MERGE_ATTEMPTS);
    expect(repository.subjects()).toEqual(Array(MERGE_ATTEMPTS).fill("change"));
  });

  test.each([["passing", false], ["failing", true]] as const)("the merged branch, during the %s checks of every attempt: branch_moved, the target untouched", async (_name, failing) => {
    const before = tip();
    const request = merges.request("one", { "one.txt": "1" });
    let head = "";

    const result = await merge(whileChecking(request, () => { head = git(request.cwd, "rev-parse", "HEAD"); commitArrives(request.cwd); }, failing));

    expect(result).toEqual({ kind: "branch_moved", head });
    expect(merges.runs).toHaveLength(MERGE_ATTEMPTS);
    expect(tip()).toBe(before);
  });

  test("the merged branch, right before the move: the commit stays on its branch", async () => {
    const request = merges.request("one", { "one.txt": "1" });
    const checked = git(request.cwd, "rev-parse", "HEAD");

    const result = await merge({ ...request, beforeMove: () => void commitArrives(request.cwd) });

    expect(result.kind).toBe("landed");
    expect(tip()).toBe(checked);
    expect(tip("one^")).toBe(checked);
  });
});
