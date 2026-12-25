/** Batches of the queue through `merge`, on real temporary repositories with stubbed commands as the merge gates. */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { CheckRun, Sharing } from "../src/index.ts";
import { Merges, Repository, type Request, type Result } from "./repository-kit.ts";

let repository: Repository;
let merges: Merges;

beforeEach(() => {
  repository = new Repository({ "a.txt": "a\n" });
  merges = new Merges(repository);
});

afterEach(() => repository.remove());

const requests = (...names: string[]): Request[] => names.map((name) => merges.request(name, { [`${name}.txt`]: name }));
const kinds = (results: Result[]) => results.map((result) => result.kind);

/** `request` sharing runs as `overrides` says. */
function sharing(request: Request, overrides: Partial<Sharing>): Request {
  return { ...request, checks: { run: request.checks!.run, sharing: merges.sharing(overrides) } };
}

describe("a batch", () => {
  test("lands every merge as its own commit in order, on one run of them all", async () => {
    const checked: string[] = [];
    const three = requests("one", "two", "three").map((request) => ({ ...request, checked: () => void checked.push(request.branch) }));

    expect(kinds(await merges.runQueued(three))).toEqual(["landed", "landed", "landed"]);

    expect(merges.runs).toEqual(["a.txt one.txt three.txt two.txt"]);
    expect(checked).toEqual(["one"]);
    expect(repository.subjects()).toEqual(["one", "two", "three"]);
  });

  test("of size 1 gives every merge its own run", async () => {
    const two = requests("one", "two").map((request) => sharing(request, { size: 1 }));

    expect(kinds(await merges.runQueued(two))).toEqual(["landed", "landed"]);

    expect(merges.runs).toHaveLength(2);
  });

  test("takes no more merges than its size", async () => {
    const three = requests("one", "two", "three").map((request) => sharing(request, { size: 2 }));

    expect(kinds(await merges.runQueued(three))).toEqual(["landed", "landed", "landed"]);

    expect(merges.runs).toEqual(["a.txt one.txt two.txt", "a.txt one.txt three.txt two.txt"]);
  });

  test.each([
    ["tested stacks", {}],
    ["dropped files", { gates: "gates", tested: { one: "HEAD~1" } }],
  ])("reads a verdict without its %s as none", async (_field, verdict) => {
    mkdirSync(repository.queueDir(), { recursive: true });
    writeFileSync(join(repository.queueDir(), "batch.json"), JSON.stringify(verdict));

    expect(kinds(await merges.runQueued(requests("one", "two")))).toEqual(["landed", "landed"]);

    expect(merges.runs).toEqual(["a.txt one.txt two.txt"]);
  });

  test("that fails leaves each tested alone, and only the broken one is refused", async () => {
    expect(kinds(await merges.runQueued(requests("one", "bad", "three")))).toEqual(["landed", "checks_failed", "landed"]);

    // The batch, then one, bad and three: no second batch.
    expect(merges.runs).toEqual(["a.txt bad.txt one.txt three.txt", "a.txt one.txt", "a.txt bad.txt one.txt", "a.txt one.txt three.txt"]);
    expect(repository.subjects()).toEqual(["one", "three"]);
  });

  test("that could not run leaves each tested alone", async () => {
    const [one, two] = requests("one", "two");
    const run: NonNullable<Request["checks"]>["run"] = async (subject) => {
      if (subject.kind === "batch") throw new Error("no folder");
      return merges.runChecks(one!.cwd, subject);
    };

    expect(kinds(await merges.runQueued([{ ...one!, checks: { run, sharing: merges.sharing() } }, two!]))).toEqual(["landed", "landed"]);

    expect(merges.runs).toHaveLength(2);
  });

  test("whose verdict cannot be written lands the tester, the others run alone", async () => {
    // A folder where the verdict's file goes.
    mkdirSync(join(repository.queueDir(), "batch.json"), { recursive: true });

    expect(kinds(await merges.runQueued(requests("one", "two")))).toEqual(["landed", "landed"]);

    expect(merges.runs).toHaveLength(2);
  });

  test("leaves out a merge that conflicts with the stack", async () => {
    const clashing = [merges.request("one", { "a.txt": "one\n" }), merges.request("clash", { "a.txt": "clash\n" }), ...requests("three")];

    const results = await merges.runQueued(clashing);

    expect(kinds(results)).toEqual(["landed", "stopped", "landed"]);
    expect(merges.runs).toEqual(["a.txt three.txt"]);
    expect(repository.subjects()).toEqual(["one", "three"]);
  });

  test("ends at a merge with another key", async () => {
    const [one, two, three] = requests("one", "two", "three");

    expect(kinds(await merges.runQueued([one!, sharing(two!, { key: "other" }), three!]))).toEqual(["landed", "landed", "landed"]);

    expect(merges.runs).toHaveLength(3);
  });

  test("does not cover files that changed since, but for the unchecked ones", async () => {
    const moved = join(repository.folder, "moved");
    // A commit past the queue, during the first run.
    merges.commands = [["sh", "-c", `test -f ${moved} || { touch ${moved} && cd ${repository.primary} && echo m > moved.txt && git add moved.txt && git commit -qm moved; }`]];

    expect(kinds(await merges.runQueued(requests("one", "two")))).toEqual(["landed", "landed"]);

    expect(repository.subjects()).toEqual(["moved", "one", "two"]);
    expect(merges.runs.at(-1)).toBe("a.txt moved.txt one.txt two.txt");
  });

  test("covers landings that differ in unchecked and dropped files only", async () => {
    const landing = (name: string): Request => {
      const request = merges.request(name, { [`${name}.txt`]: name, [`${name}.dropped`]: "" });
      const prepare: Request["prepare"] = async (attempt) => {
        const prepared = await request.prepare(attempt);
        if (prepared.kind === "stopped") return prepared;
        repository.write(request.cwd, { "log.md": name });
        Bun.spawnSync(["git", "rm", "-q", `${name}.dropped`], { cwd: request.cwd });
        const head = repository.commit(request.cwd, {});
        return { kind: "ready", candidate: { ...prepared.candidate, head } };
      };
      return sharing({ ...request, prepare }, { drops: [`${name}.dropped`], isUnchecked: (path) => path === "log.md" });
    };

    expect(kinds(await merges.runQueued([landing("one"), landing("two")]))).toEqual(["landed", "landed"]);

    expect(merges.runs).toHaveLength(1);
  });

  test("whose run was killed says nothing about the others", async () => {
    const killed: CheckRun = { failing: { argv: ["gate"], killed: true } };
    const [one, two, three] = requests("one", "two", "three");
    const checked: CheckRun[] = [];
    const cancelled: Request = { ...one!, checked: (run) => void checked.push(run), checks: { run: async () => killed, sharing: merges.sharing() } };

    expect(kinds(await merges.runQueued([cancelled, two!, three!]))).toEqual(["checks_failed", "landed", "landed"]);

    expect(checked).toEqual([killed]);
    expect(merges.runs).toEqual(["a.txt three.txt two.txt"]);
  });
});
