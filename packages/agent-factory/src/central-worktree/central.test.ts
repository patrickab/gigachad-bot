/** `ownChangeBase` and `ownChangeBaseSince` over real git repos: the diff from them to a branch's tip is the branch's own change. */
import { describe, expect, test } from "bun:test";
import { git } from "../base/base-test-kit.ts";
import { makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { commit } from "../wave/wave-test-kit.ts";
import { ownChangeBase, ownChangeBaseSince, RULES, type CentralBranch } from "./central.ts";

useCoreFixture();

/** A repo checked out on `work`, which holds one commit of its own, beside `up`, both forked from `main`. */
function makeBranches(): { repo: string; central: CentralBranch } {
  const repo = makeRepo();
  commit(repo, "shared.txt", "base\n", "feat: shared");
  git(repo, "branch", "up");
  git(repo, "switch", "--quiet", "-c", "work");
  commit(repo, "own.txt", "own\n", "feat: own");
  const central: CentralBranch = { kind: "wave", id: "w1", repo, branch: "work", target: "main", worktree: null, rules: RULES.wave, sources: [], startedOn: null };
  return { repo, central };
}

const UPSTREAM = { id: "w0", label: "upstream", ref: "refs/heads/up" };

function commitOn(repo: string, branch: string, file: string, text: string): void {
  git(repo, "switch", "--quiet", branch);
  commit(repo, file, text, `feat: ${file} on ${branch}`);
  git(repo, "switch", "--quiet", "work");
}

function merge(repo: string, into: string, from: string): void {
  git(repo, "switch", "--quiet", into);
  git(repo, "merge", "--quiet", "--no-ff", "--no-edit", from);
  git(repo, "switch", "--quiet", "work");
}

async function ownFiles(central: CentralBranch): Promise<string[]> {
  return git(central.repo, "diff", "--name-only", await ownChangeBase(central), central.branch).split("\n");
}

describe("ownChangeBaseSince", () => {
  async function ownDiffSince(central: CentralBranch, since: string): Promise<string | null> {
    const base = await ownChangeBaseSince(central, since);
    return base === null ? null : git(central.repo, "diff", base, central.branch);
  }

  test("what the target and a source brought in after the commit is not in the diff, a fix is", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "up", "shared.txt", "up\n");
    merge(repo, "work", "up");
    const since = git(repo, "rev-parse", "work");
    // The source reaches the target too and moves on: two merge bases, neither of which holds the other's lines.
    merge(repo, "main", "up");
    commitOn(repo, "main", "main.txt", "main\n");
    commitOn(repo, "up", "shared.txt", "up again\n");
    merge(repo, "work", "main");
    merge(repo, "work", "up");
    const withSource = { ...central, sources: [UPSTREAM] };
    expect(await ownDiffSince(withSource, since)).toBe("");

    commit(repo, "fix.txt", "fix\n", "fix: own");
    const fixDiff = git(repo, "diff", "work^", "work");
    expect(await ownDiffSince(withSource, since)).toBe(fixDiff);
  });

  test("a resolution of a text conflict is in the diff, also one that kept the branch's lines", async () => {
    const { repo, central } = makeBranches();
    const since = commit(repo, "shared.txt", "work\n", "feat: change shared");
    commitOn(repo, "main", "shared.txt", "main\n");
    git(repo, "merge", "--quiet", "--no-edit", "-X", "ours", "main");

    const diff = await ownDiffSince(central, since);
    expect(diff).toContain("-main");
    expect(diff).not.toContain("own.txt");
  });

  test("a conflict on a file the target deleted leaves no markers: null", async () => {
    const { repo, central } = makeBranches();
    const since = commit(repo, "shared.txt", "work\n", "feat: change shared");
    git(repo, "switch", "--quiet", "main");
    git(repo, "rm", "--quiet", "shared.txt");
    git(repo, "commit", "--quiet", "-m", "feat: drop shared");
    git(repo, "switch", "--quiet", "work");
    expect(() => git(repo, "merge", "--quiet", "--no-edit", "main")).toThrow();
    git(repo, "rm", "--quiet", "shared.txt");
    git(repo, "commit", "--quiet", "--no-edit");

    expect(await ownDiffSince(central, since)).toBeNull();
  });
});

describe("ownChangeBase", () => {
  test("without a source, what the target gained is not the branch's change", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "main", "main.txt", "main\n");
    merge(repo, "work", "main");
    commitOn(repo, "main", "later.txt", "later\n");

    expect(await ownFiles(central)).toEqual(["own.txt"]);
  });

  test("a source that also landed on the target leaves the branch's resolution in its change", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "main", "shared.txt", "main\n");
    merge(repo, "work", "main");
    commitOn(repo, "up", "shared.txt", "up\n");
    git(repo, "merge", "--quiet", "--no-commit", "-X", "theirs", "up");
    git(repo, "commit", "--quiet", "--no-edit");
    git(repo, "switch", "--quiet", "main");
    git(repo, "merge", "--quiet", "--no-ff", "--no-edit", "-X", "ours", "up");
    git(repo, "switch", "--quiet", "work");

    expect(await ownFiles({ ...central, sources: [UPSTREAM] })).toEqual(["own.txt", "shared.txt"]);
  });

  test("what an open source brought is not the branch's change", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "up", "up.txt", "up\n");
    commitOn(repo, "main", "main.txt", "main\n");
    merge(repo, "work", "main");
    merge(repo, "work", "up");

    expect(await ownFiles({ ...central, sources: [UPSTREAM] })).toEqual(["own.txt"]);
  });

  test("a source that also arrived through the target is not the branch's change", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "up", "up.txt", "up\n");
    merge(repo, "work", "up");
    commitOn(repo, "main", "main.txt", "main\n");
    merge(repo, "work", "main");
    merge(repo, "main", "up");

    expect(await ownFiles({ ...central, sources: [UPSTREAM] })).toEqual(["own.txt"]);
  });

  test("a resolution of a conflict between target and source is the branch's change", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "up", "shared.txt", "up\n");
    commitOn(repo, "main", "shared.txt", "main\n");
    merge(repo, "work", "main");
    expect(() => git(repo, "merge", "--quiet", "--no-edit", "up")).toThrow();
    commit(repo, "shared.txt", "main and up\n", "merge up");

    expect(await ownFiles({ ...central, sources: [UPSTREAM] })).toEqual(["own.txt", "shared.txt"]);
  });

  test("a file the target deleted and a source changed counts as own when the branch keeps it", async () => {
    const { repo, central } = makeBranches();
    commitOn(repo, "up", "shared.txt", "up\n");
    git(repo, "switch", "--quiet", "main");
    git(repo, "rm", "--quiet", "shared.txt");
    git(repo, "commit", "--quiet", "-m", "feat: drop shared");
    git(repo, "switch", "--quiet", "work");
    merge(repo, "work", "main");
    expect(() => git(repo, "merge", "--quiet", "--no-edit", "up")).toThrow();
    git(repo, "add", "shared.txt");
    git(repo, "commit", "--quiet", "--no-edit");

    expect(await ownFiles({ ...central, sources: [UPSTREAM] })).toEqual(["own.txt", "shared.txt"]);
  });
});
