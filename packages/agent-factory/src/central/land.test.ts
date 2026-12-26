/**
 * Landing a central branch (`land.ts`) in a real git repository: what each value of `landsAs` makes of its commits and
 * what `landingGates` lets a landing skip. The rules all kinds share are in `kinds.test.ts`.
 */
import { describe, expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { COMMITS_REF, landingOf, makeCentralWithWork } from "./central-test-kit.ts";
import { landCentral } from "./land.ts";

useCoreFixture();

function commit(cwd: string, file: string, text: string): string {
  writeFileSync(join(cwd, file), text);
  git(cwd, "add", file);
  git(cwd, "commit", "-qm", `feat: ${file}`);
  return git(cwd, "rev-parse", "HEAD");
}

const newCommits = (repo: string, since: string): string[] => git(repo, "log", "--format=%s", `${since}..main`).split("\n");

describe("landCentral", () => {
  test("a plan behind its target lands with every commit reachable from the target", async () => {
    const repo = makeRepo();
    const central = await makeCentralWithWork("plan", repo);
    const landing = await landingOf(central);
    const tip = git(repo, "rev-parse", central.branch);
    const targetTip = commit(repo, "main.txt", "main\n");

    const { result } = await landCentral(central, landing);

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    for (const kept of [tip, targetTip]) expect(git(repo, "merge-base", kept, "main")).toBe(kept);
  });

  test("a wave lands as one commit on the target, its commits kept under the ref", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", "gates: []\nrender_map: false\n");
    const central = await makeCentralWithWork("wave", repo);
    const [before, tip] = [git(repo, "rev-parse", "main"), git(repo, "rev-parse", central.branch)];

    await landCentral(central, await landingOf(central));

    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    expect(git(repo, "rev-parse", COMMITS_REF)).toBe(tip);
  });

  test("a chat lands as one commit that holds its uncommitted changes", async () => {
    const repo = makeRepo();
    const central = await makeCentralWithWork("chat", repo);
    const before = git(repo, "rev-parse", "main");
    writeFileSync(join(central.worktree!, "open.txt"), "open\n");

    await landCentral(central, await landingOf(central));

    expect(newCommits(repo, before)).toEqual(["feat: landed"]);
    expect(git(repo, "show", "main:open.txt")).toBe("open");
  });

  test("the merge gates do not run again on the proven commit", async () => {
    const repo = makeRepo();
    commit(repo, "factory.yaml", 'gates: []\nmerge_gates: [["false"]]\n');
    const central = await makeCentralWithWork("plan", repo);
    const provenCommit = git(repo, "rev-parse", central.branch);

    const { result } = await landCentral(central, { ...(await landingOf(central)), provenCommit });

    expect(result.kind).toBe("merged");
  });

  test("only a kind on blocking gates may skip them", async () => {
    const repo = makeRepo();
    const central = await makeCentralWithWork("plan", repo);
    const before = git(repo, "rev-parse", "main");

    await expect(landCentral(central, { ...(await landingOf(central)), skipsGates: true })).rejects.toThrow();

    expect(git(repo, "rev-parse", "main")).toBe(before);
  });
});
