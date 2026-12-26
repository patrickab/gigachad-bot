/**
 * Landing a central branch (`land.ts`) in a real git repository: what each value of `landsAs` makes of its commits and
 * what `landingGates` lets a landing skip. The rules all kinds share are in `kinds.test.ts`.
 */
import { describe, expect, test } from "bun:test";
import { writeFileSync } from "node:fs";
import { join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { COMMITS_REF, landingOf, makeCentral, makeCentralWithWork } from "./central-test-kit.ts";
import { landCentral } from "./land.ts";

useCoreFixture();

function commit(cwd: string, file: string, text: string): string {
  writeFileSync(join(cwd, file), text);
  git(cwd, "add", file);
  git(cwd, "commit", "-qm", `feat: ${file}`);
  return git(cwd, "rev-parse", "HEAD");
}

const parentsOf = (repo: string, revision: string): string[] => git(repo, "show", "-s", "--format=%P", revision).split(" ");

const newCommits = (repo: string, since: string): string[] => git(repo, "log", "--format=%s", `${since}..main`).split("\n");

describe("landCentral", () => {
  const COLLECTING_KINDS = ["plan", "wave"] as const;

  test.each(COLLECTING_KINDS)("a %s lands as a merge commit of the target's former tip and its own last commit, which its ref keeps", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const [before, tip] = [git(repo, "rev-parse", "main"), git(repo, "rev-parse", central.branch)];

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    expect(parentsOf(repo, "main")).toEqual([before, tip]);
    expect([git(repo, "rev-parse", central.branch), git(repo, "rev-parse", COMMITS_REF)]).toEqual([tip, tip]);
    // The map is rendered into the merge commit itself.
    expect(git(repo, "diff", "--name-only", tip, "main")).toContain(".docs/module-map.md");
  });

  test.each(COLLECTING_KINDS)("a %s behind its target gets it merged in, none of its commits rewritten", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    const tip = git(repo, "rev-parse", central.branch);
    const targetTip = commit(repo, "main.txt", "main\n");

    await landCentral(central, landing);

    const [formerTarget, lastCommit] = parentsOf(repo, "main");
    expect(formerTarget).toBe(targetTip);
    expect(parentsOf(repo, lastCommit)).toEqual([tip, targetTip]);
  });

  test.each(COLLECTING_KINDS)("a %s whose files the target holds already lands with a merge commit too", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentralWithWork(kind, repo);
    const landing = await landingOf(central);
    // The target has the branch's change by another way.
    commit(repo, "c.txt", "c\n");
    const targetTip = commit(repo, "b.txt", "b\n");

    const { result } = await landCentral(central, { ...landing, config: { ...landing.config, render_map: false } });

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main"), files: 0 } });
    expect(parentsOf(repo, "main")).toEqual([targetTip, git(repo, "rev-parse", central.branch)]);
  });

  test.each(COLLECTING_KINDS)("a %s whose last commit is the target's tip lands as a commit on that tip alone", async (kind) => {
    const repo = makeRepo();
    const central = await makeCentral(kind, repo);
    const targetTip = git(repo, "rev-parse", "main");

    const { result } = await landCentral(central, await landingOf(central));

    expect(result).toMatchObject({ kind: "merged", merge: { commit: git(repo, "rev-parse", "main") } });
    expect(parentsOf(repo, "main")).toEqual([targetTip]);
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
