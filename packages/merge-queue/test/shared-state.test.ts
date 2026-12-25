/**
 * The queue's files, which older factory releases working in the same repository read and write: their names and shapes
 * are written out here literally.
 */
import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { procStart } from "memory-store";
import { merge } from "../src/index.ts";
import { git, Merges, Repository, until, type Request } from "./repository-kit.ts";

const TARGET = "release/next";
const UUID = "[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}";

let repository: Repository;
let merges: Merges;
let queueDir: string;

beforeEach(() => {
  repository = new Repository({ "a.txt": "a\n" });
  git(repository.primary, "branch", TARGET);
  merges = new Merges(repository);
  queueDir = join(repository.primary, ".git", "factory-merge-pool", "targets", "release%2Fnext");
});

afterEach(() => repository.remove());

const request = (name: string): Request => merges.request(name, { [`${name}.txt`]: name }, TARGET);
const readJson = (...path: string[]) => JSON.parse(readFileSync(join(queueDir, ...path), "utf8"));
const waiting = () => readdirSync(join(queueDir, "waiting"));

/** A marker as an older release writes it, of a merge waiting in this process. */
async function writeOlderMarker(id: string, branch: string, gates: string): Promise<string> {
  const name = `${process.pid}-${await procStart(process.pid)}-${process.ppid}-${crypto.randomUUID()}`;
  mkdirSync(join(queueDir, "waiting"), { recursive: true });
  writeFileSync(join(queueDir, "waiting", name), `{"owner":{"id":"${id}","branch":"${branch}","gates":"${gates}","dropped":[]},"priority":false,"at":1}`);
  return name;
}

describe("the queue's files", () => {
  test("a waiting merge's marker and the turn's hold have the shared names and shapes", async () => {
    const slot = (await repository.queue(TARGET).holdFree())!;
    const one = request("one");
    const merging = merge({ ...one, checks: { run: one.checks!.run, sharing: merges.sharing({ drops: ["one.dropped"] }) } });
    await until(async () => (await repository.queue(TARGET).look()).length === 1);

    const [name = ""] = waiting();
    expect(name).toMatch(new RegExp(`^${process.pid}-\\d+-${process.ppid}-${UUID}$`));
    expect(readJson("waiting", name)).toEqual({
      owner: { id: expect.stringMatching(new RegExp(`^${UUID}$`)), branch: "one", gates: "gates", dropped: ["one.dropped"] },
      priority: false,
      at: expect.any(Number),
    });
    expect(readdirSync(join(queueDir, "1"))).toEqual(["hold"]);
    await repository.queue(TARGET).release(slot);
    expect((await merging).kind).toBe("landed");
  });

  test.each([
    ["passed", "one", (commits: string[]) => ({ tested: { one: commits[0], two: commits[1] }, failed: [] })],
    ["failed", "bad", () => ({ tested: {}, failed: [expect.any(String), expect.any(String)] })],
  ] as const)("batch.json of a %s batch has the shared shape", async (_name, first, verdict) => {
    const stacks: string[] = [];
    let written: unknown;
    const [one, two] = [request(first), request("two")];
    const sharing = merges.sharing();
    const stack = async (onto: string, branch: string) => {
      const commit = await sharing.stack(onto, branch);
      stacks.push(onto, commit!);
      return commit;
    };
    const leader: Request = {
      ...one,
      checked: () => void (written ??= readJson("batch.json")),
      checks: { run: one.checks!.run, sharing: { ...sharing, stack } },
    };

    await merges.runQueued([leader, two], TARGET);

    expect(written).toEqual({ gates: "gates", dropped: [], ...verdict(stacks) });
  });

  test("a merge an older release queued goes first", async () => {
    const older = await writeOlderMarker("older", "older", "gates");
    let isStopped = false;
    const merging = merge({ ...request("one"), stop: () => isStopped });
    await until(() => waiting().length === 2);
    isStopped = true;

    expect((await merging).kind).toBe("cancelled");
    expect(waiting()).toEqual([older]);
  });

  test("a merge an older release queued behind the turn shares its run", async () => {
    request("older");
    const two = request("two");
    const prepare: Request["prepare"] = async (attempt) => {
      await writeOlderMarker("older", "older", "gates");
      return two.prepare(attempt);
    };

    expect((await merge({ ...two, prepare })).kind).toBe("landed");

    expect(merges.runs).toEqual(["a.txt older.txt two.txt"]);
  });

  test.each([
    ["covering its branch", (head: string) => `{"gates":"gates","dropped":[],"tested":{"one":"${head}"},"failed":[]}`, 0],
    ["of other gates", (head: string) => `{"gates":"other","dropped":[],"tested":{"one":"${head}"},"failed":[]}`, 1],
  ] as const)("an older release's batch.json %s is honoured", async (_name, verdict, runs) => {
    const one = request("one");
    mkdirSync(queueDir, { recursive: true });
    writeFileSync(join(queueDir, "batch.json"), verdict(git(one.cwd, "rev-parse", "HEAD")));

    expect((await merge(one)).kind).toBe("landed");

    expect(merges.runs).toHaveLength(runs);
  });
});
