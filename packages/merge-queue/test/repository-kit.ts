/**
 * Real temporary git repositories for this package's tests, the `Commands` that run in them, and merges of their
 * branches as a caller of `merge` would build them, with stubbed commands as checks.
 * The repository has its own identity and ignores the user's signing: what runs in it needs no environment of its own.
 */
import { mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { pool, type Pool } from "memory-store/slot-pool";
import { merge, type CheckRun, type CheckSubject, type Commands, type Exec, type MergeRequest, type QueueResult, type Sharing } from "../src/index.ts";

const exec: Exec = async (argv, { cwd, env }) => {
  const child = Bun.spawn(argv, { cwd, env: { ...process.env, ...env }, stdout: "pipe", stderr: "pipe" });
  const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited]);
  return { exitCode, killed: false, stdout, stdoutTruncated: false, output: stdout + stderr };
};

export const commands: Commands = { exec, cleanup: exec };

export function git(cwd: string, ...args: string[]): string {
  const result = Bun.spawnSync(["git", ...args], { cwd });
  if (result.exitCode !== 0) throw new Error(`git ${args.join(" ")}: ${result.stderr.toString()}`);
  return result.stdout.toString().trim();
}

export class Repository {
  readonly folder = realpathSync(mkdtempSync(join(tmpdir(), "merge-queue-")));
  /** The primary checkout, on `main`. */
  readonly primary = join(this.folder, "repository");

  /** One commit on `main` holding `files`. */
  constructor(files: Record<string, string>) {
    git(this.folder, "init", "--quiet", "-b", "main", this.primary);
    git(this.primary, "config", "user.name", "test");
    git(this.primary, "config", "user.email", "test@test");
    git(this.primary, "config", "commit.gpgsign", "false");
    this.commit(this.primary, files);
  }

  /** A worktree on the new branch `branch`, started at `main`. */
  addWorktree(branch: string): string {
    const path = join(this.folder, branch);
    git(this.primary, "worktree", "add", "--quiet", "-b", branch, path, "main");
    return path;
  }

  /** Writes `files` into `checkout` and commits them; answers the commit. */
  commit(checkout: string, files: Record<string, string>): string {
    this.write(checkout, files);
    git(checkout, "add", "-A");
    git(checkout, "commit", "--quiet", "-m", "change");
    return git(checkout, "rev-parse", "HEAD");
  }

  write(checkout: string, files: Record<string, string>): void {
    for (const [path, text] of Object.entries(files)) writeFileSync(join(checkout, path), text);
  }

  read(checkout: string, path: string): string {
    return readFileSync(join(checkout, path), "utf8");
  }

  remove(): void {
    rmSync(this.folder, { recursive: true, force: true });
  }

  /** The subjects of the commits on `branch` after the first, oldest first. */
  subjects(branch = "main"): string[] {
    return git(this.primary, "log", "--reverse", "--format=%s", branch).split("\n").slice(1);
  }

  queueDir(target = "main"): string {
    return join(this.primary, ".git", "factory-merge-pool", "targets", encodeURIComponent(target));
  }

  queue(target = "main"): Pool<unknown> {
    return pool({ dir: this.queueDir(target), size: 1, pollMs: 10 });
  }
}

export type Request = Extract<MergeRequest<string, CheckRun>, { skipsQueue?: false }>;
export type Result = QueueResult<string, CheckRun>;

/** Waits until `check` holds; the test's timeout ends a wait that never does. */
export async function until(check: () => boolean | Promise<boolean>): Promise<void> {
  while (!(await check())) await Bun.sleep(10);
}

/** Runs `argvs` in `cwd` up to the first that fails, as a caller's full list of checks. */
async function runCommands(argvs: string[][], cwd: string): Promise<CheckRun> {
  for (const argv of argvs) {
    const result = await exec(argv, { cwd });
    if (result.exitCode !== 0) return { failing: { argv, killed: false } };
  }
  return { failing: null };
}

/** The merges of one repository, and what their checks saw. */
export class Merges {
  /** The files each check run saw, one entry per run. */
  readonly runs: string[] = [];
  /** Three commands standing for a full list of merge gates: the last refuses a tree with `bad.txt`. */
  commands: string[][] = [["true"], ["git", "diff", "--quiet", "HEAD"], ["test", "!", "-f", "bad.txt"]];

  constructor(readonly repository: Repository) {}

  /** Runs the checks of `subject`: a batch's stack in a worktree of its own. */
  async runChecks(cwd: string, subject: CheckSubject): Promise<CheckRun> {
    let folder = cwd;
    if (subject.kind === "batch") {
      folder = join(this.repository.folder, `batch-${this.runs.length}`);
      git(cwd, "worktree", "add", "--quiet", "--detach", folder, subject.commit);
    }
    this.runs.push(git(folder, "ls-files").split("\n").join(" "));
    return runCommands(this.commands, folder);
  }

  sharing(overrides: Partial<Sharing> = {}): Sharing {
    const { primary } = this.repository;
    const stack = async (onto: string, branch: string) => {
      const tree = git(primary, "merge-tree", "--write-tree", onto, branch);
      return git(primary, "commit-tree", tree, "-p", onto, "-p", branch, "-m", "batch");
    };
    return { key: "gates", size: 4, drops: [], isUnchecked: () => false, stack, ...overrides };
  }

  /** A merge of a new branch `name`, one commit holding `files`, into `target`; a conflicting rebase stops it. */
  request(name: string, files: Record<string, string>, target = "main"): Request {
    const { repository } = this;
    const cwd = repository.addWorktree(name);
    repository.write(cwd, files);
    git(cwd, "add", "-A");
    git(cwd, "commit", "--quiet", "-m", name);
    return {
      ...commands,
      cwd,
      branch: name,
      target,
      stop: () => false,
      status: () => undefined,
      whileWaiting: async () => null,
      prepare: async () => {
        if (Bun.spawnSync(["git", "rebase", "--quiet", target], { cwd }).exitCode !== 0) {
          git(cwd, "rebase", "--abort");
          return { kind: "stopped", stop: "conflict" };
        }
        return { kind: "ready", candidate: { head: git(cwd, "rev-parse", "HEAD"), base: git(cwd, "rev-parse", target), isProven: false } };
      },
      checked: () => undefined,
      seal: async (candidate) => ({ kind: "sealed", commit: candidate.head }),
      beforeMove: () => undefined,
      landed: async () => undefined,
      checks: { run: (subject) => this.runChecks(cwd, subject), sharing: this.sharing() },
    };
  }

  /** Starts `requests` in order behind a held turn of `target`'s queue, then lets them go. */
  async runQueued(requests: Request[], target = "main"): Promise<Result[]> {
    const queue = this.repository.queue(target);
    const slot = (await queue.holdFree())!;
    const freed = Promise.withResolvers<unknown>();
    const running: Promise<Result>[] = [];
    for (const request of requests) {
      running.push(merge(waitingFor(request, running.at(-1) ?? freed.promise)));
      await until(async () => (await queue.look()).length === running.length);
    }
    await queue.release(slot);
    freed.resolve(undefined);
    return Promise.all(running);
  }
}

/** `request` with its waits in the queue lasting until `ahead` ended, not the poll interval. */
function waitingFor(request: Request, ahead: Promise<unknown>): Request {
  const waiting: Exec = async (argv, options) => {
    if (argv[0] !== "sleep") return request.exec(argv, options);
    await ahead;
    return request.exec(["true"], options);
  };
  return { ...request, exec: waiting };
}
