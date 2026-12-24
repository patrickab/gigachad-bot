import { afterAll, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { ReviewPreview } from "../base/config.ts";
import { CommandRunner, runCommand, type Exec } from "../base/run.ts";
import { lookPiSlots } from "../pool/pi-slots.ts";
import { caseDir, git, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { isUiCheckDue, recordedUiChecks, withWavePreview, type PreviewState, type WavePreviewDeps, type WavePreviewRequest } from "./review-preview.ts";

useCoreFixture();
const server = Bun.serve({ port: 0, fetch: () => new Response("preview") });
afterAll(() => server.stop(true));

type PreviewRepo = { repo: string; commit: string; logs: string; declaration: ReviewPreview };
/** A repository whose reviewed commit holds a start script of body `startBody` and a stop script; both log their `FACTORY_TASK_ID`, cwd and commit into `logs`. */
function previewRepo(startBody: string, readyTimeoutSeconds = 60): PreviewRepo {
  const repo = makeRepo();
  const logs = join(caseDir, "logs");
  mkdirSync(logs);
  const logTo = (name: string) => `{ echo "$FACTORY_TASK_ID"; pwd; git rev-parse HEAD; } >> ${join(logs, name)}`;
  writeFileSync(join(repo, "start.sh"), `${logTo("start.log")}\n${startBody}\n`);
  writeFileSync(join(repo, "stop.sh"), `${logTo("stop.log")}\n`);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "preview scripts");
  const commit = git(repo, "rev-parse", "HEAD");
  git(repo, "commit", "--quiet", "--allow-empty", "-m", "later");
  const declaration = { start: ["bash", "start.sh"], stop: ["bash", "stop.sh"], user_visible: ["src/frontend/**"], ready_timeout_s: readyTimeoutSeconds };
  return { repo, commit, logs, declaration };
}

/** The deps of a review nobody cancels: real commands, with agent-browser (a CLI the factory does not own) faked: its closed sessions. */
function depsWithFakeBrowser(): { deps: WavePreviewDeps; closedSessions: string[] } {
  const closedSessions: string[] = [];
  const exec: Exec = async (argv, options) => {
    if (argv[0] !== "agent-browser") return runCommand(argv, options);
    closedSessions.push(argv[argv.indexOf("--session") + 1]!);
    return { exitCode: 0, killed: false, timedOut: false, durationMs: 0, stdout: "", stdoutTruncated: false, output: "", pipesLeftOpen: false };
  };
  return { deps: { exec, cleanup: exec, cancelled: () => false, log }, closedSessions };
}

/** Puts an `agent-browser` first on PATH whose close ends only once the preview's stop has run, then logs its arguments. */
function fakeBrowserClosingAfterStop(logs: string): void {
  const bin = join(caseDir, "bin");
  mkdirSync(bin);
  const script = `#!/bin/sh
for _ in $(seq 100); do
  [ -s ${join(logs, "stop.log")} ] && echo "$*" >> ${join(logs, "browser.log")} && exit 0
  sleep 0.05
done
exit 1
`;
  writeFileSync(join(bin, "agent-browser"), script, { mode: 0o755 });
  process.env.PATH = `${bin}:${process.env.PATH}`;
}

/** Deps on a real `CommandRunner` as the wave runner's; `ownersAtCleanup`: the borrowed folder and its owner as each clean-up command ended. */
function cancellableDeps(runner: CommandRunner): { deps: WavePreviewDeps; ownersAtCleanup: unknown[] } {
  const ownersAtCleanup: unknown[] = [];
  const cleanup: Exec = async (argv, options) => {
    const result = await runner.cleanup(argv, options);
    ownersAtCleanup.push(...(await lookPiSlots()).slots.map(({ slot, owner }) => [slot.dir, owner]));
    return result;
  };
  return { deps: { exec: runner.run, cleanup, cancelled: () => runner.cancelled, log }, ownersAtCleanup };
}

function request({ repo, commit, declaration }: PreviewRepo, changed: string[]): WavePreviewRequest {
  return { declaration, changed, waveId: "wave-full-id", repo, commit, session: "review-wave-full-id-2", screenshots: join(caseDir, "shots") };
}

const log = () => undefined;
const readLog = ({ logs }: PreviewRepo, name: string) => readFileSync(join(logs, name), "utf8").trim().split("\n");

describe("isUiCheckDue", () => {
  const declaration = { start: ["true"], stop: ["true"], user_visible: ["src/frontend/**"], ready_timeout_s: 60 };
  const cases: [string, ReviewPreview | undefined, string[], boolean][] = [
    ["a changed path matches user_visible", declaration, ["src/backend/api.ts", "src/frontend/list.tsx"], true],
    ["no changed path matches", declaration, ["src/backend/api.ts"], false],
    ["no review_preview declared", undefined, ["src/frontend/list.tsx"], false],
  ];
  for (const [name, given, changed, isDue] of cases) {
    test(name, () => expect(isUiCheckDue(given, changed)).toBe(isDue));
  }
});

describe("withWavePreview", () => {
  test("a change outside the user-visible globs runs no preview and leases no pi-slot", async () => {
    const source = previewRepo(`echo ${server.url.href}`);
    const { deps } = depsWithFakeBrowser();
    const preview = await withWavePreview(request(source, ["src/backend/api.ts"]), deps, async (state) => state);
    expect(preview).toBeNull();
    expect(existsSync(join(source.logs, "start.log"))).toBe(false);
    expect(existsSync(join(source.logs, "stop.log"))).toBe(false);
    expect((await lookPiSlots()).slots).toEqual([]);
  });

  test("a ready preview hands its URL; the browser closes and stop runs after the review; both get the wave's id as FACTORY_TASK_ID", async () => {
    const source = previewRepo(`echo "starting"\necho ${server.url.href}`);
    const { deps, closedSessions } = depsWithFakeBrowser();
    let isStoppedDuringReview = true;
    const preview = await withWavePreview(request(source, ["src/frontend/list.tsx"]), deps, async (state) => {
      isStoppedDuringReview = existsSync(join(source.logs, "stop.log"));
      return state;
    });
    expect(preview?.isReady).toBe(true);
    expect(preview?.isReady && preview.url).toBe(server.url.href);
    expect(preview?.isReady && preview.values.FACTORY_REVIEW_PREVIEW_URL).toBe(server.url.href);
    expect(isStoppedDuringReview).toBe(false);
    expect(closedSessions).toEqual(["review-wave-full-id-2"]);
    expect(readLog(source, "start.log")[0]).toBe("wave-full-id");
    expect(readLog(source, "stop.log")[0]).toBe("wave-full-id");
  });

  test("start and stop run in a pi-slot folder borrowed at the reviewed commit, free again after a review that throws", async () => {
    const source = previewRepo(`echo ${server.url.href}`);
    const { deps } = depsWithFakeBrowser();
    let slotsDuringReview: unknown = null;
    const review = withWavePreview(request(source, ["src/frontend/list.tsx"]), deps, async () => {
      slotsDuringReview = (await lookPiSlots()).slots.map(({ slot, owner }) => [slot.dir, owner]);
      throw new Error("the review broke");
    });
    await expect(review).rejects.toThrow("the review broke");
    const [{ slot, owner }] = (await lookPiSlots()).slots as [Awaited<ReturnType<typeof lookPiSlots>>["slots"][number]];
    expect(slotsDuringReview).toEqual([[slot.dir, { kind: "wave", id: "wave-full-id" }]]);
    expect(readLog(source, "start.log")).toEqual(["wave-full-id", slot.dir, source.commit]);
    expect(readLog(source, "stop.log")).toEqual(["wave-full-id", slot.dir, source.commit]);
    expect(owner).toBeNull();
  });

  const notReadyCases = [
    { name: "a failing start", startBody: `echo "boom: port taken"\nexit 3`, readyTimeoutSeconds: 60, tail: "boom: port taken" },
    { name: "a timed-out start", startBody: `echo "still building"\nsleep 30`, readyTimeoutSeconds: 1, tail: "still building" },
  ];
  for (const { name, startBody, readyTimeoutSeconds, tail } of notReadyCases) {
    test(`${name} still runs stop and records not_checked checks carrying its output tail`, async () => {
      const source = previewRepo(startBody, readyTimeoutSeconds);
      const { deps } = depsWithFakeBrowser();
      const preview = await withWavePreview(request(source, ["src/frontend/list.tsx"]), deps, async (state) => state);
      expect(preview?.isReady).toBe(false);
      expect(readLog(source, "stop.log")[0]).toBe("wave-full-id");
      const checks = recordedUiChecks(preview as PreviewState, ["the list shows every task"], []);
      expect(checks).toHaveLength(1);
      expect(checks?.[0]?.check).toBe("the list shows every task");
      expect(checks?.[0]?.result).toBe("not_checked");
      expect(checks?.[0]?.detail).toContain(tail);
    });
  }

  describe("a cancel of the wave's command runner", () => {
    /** Runs `source`'s preview around `review` while something cancels `runner`: both clean-up commands ended in the still leased folder. */
    async function expectCleanedUp(source: PreviewRepo, runner: CommandRunner, review: () => Promise<void>): Promise<void> {
      fakeBrowserClosingAfterStop(source.logs);
      const { deps, ownersAtCleanup } = cancellableDeps(runner);
      await withWavePreview(request(source, ["src/frontend/list.tsx"]), deps, review);
      const [{ slot, owner }] = (await lookPiSlots()).slots as [Awaited<ReturnType<typeof lookPiSlots>>["slots"][number]];
      const held = [slot.dir, { kind: "wave", id: "wave-full-id" }];
      expect(ownersAtCleanup).toEqual([held, held]);
      expect(owner).toBeNull();
      expect(readLog(source, "stop.log")).toEqual(["wave-full-id", slot.dir, source.commit]);
      expect(readLog(source, "browser.log")).toEqual(["--session review-wave-full-id-2 close"]);
    }

    test("during the review: the browser is closed and stop has run before the folder is free, stop not waiting for the browser", async () => {
      const runner = new CommandRunner();
      await expectCleanedUp(previewRepo(`echo ${server.url.href}`), runner, async () => runner.cancel());
    });

    test("during start: start is killed, no review runs, and the same clean-up follows", async () => {
      const source = previewRepo("sleep 60");
      const runner = new CommandRunner();
      let isReviewed = false;
      const cancelOnceStarted = (async () => {
        while (!existsSync(join(source.logs, "start.log"))) await Bun.sleep(20);
        runner.cancel();
      })();
      await expectCleanedUp(source, runner, async () => void (isReviewed = true));
      await cancelOnceStarted;
      expect(isReviewed).toBe(false);
    });

    test("while the preview's URL does not answer: the wait ends and the same clean-up follows", async () => {
      const runner = new CommandRunner();
      const silentServer = Bun.serve({
        port: 0,
        idleTimeout: 60,
        fetch: () => {
          runner.cancel();
          return new Promise<Response>(() => undefined);
        },
      });
      try {
        await expectCleanedUp(previewRepo(`echo ${silentServer.url.href}`), runner, async () => undefined);
      } finally {
        await silentServer.stop(true);
      }
    });
  });
});
