/** A review (`reviewer.ts`): parsing its verdict, the patch it reads, and its run as a thread in a reading folder. */
import { beforeEach, describe, expect, test } from "bun:test";
import { join } from "node:path";
import { git, noted } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "./core-test-kit.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { acquireReadingFolder } from "../pool/reading-folders.ts";
import { runRoleChild, withRoleSlot } from "../agents/role-child.ts";
import { parseFindings, parseVerdict, reviewPatch, runReviewer, type ReviewerLaunch } from "./reviewer.ts";
import { lastSlotDir, sessionFolder } from "../base/session-move.ts";
import type { Finding, UiCheck } from "../answers.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { fakePiPrompt, outsideReply, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";

const agents = useInProcessAgents();
useCoreFixture();

describe("parseFindings", () => {
  test("accepts findings, a missing line becomes null", () => {
    expect(parseFindings([{ file: "a.ts", severity: "minor", text: "typo" }, { file: "b.ts", line: 3, severity: "blocker", text: "crash" }])).toEqual([
      { file: "a.ts", line: null, severity: "minor", text: "typo" },
      { file: "b.ts", line: 3, severity: "blocker", text: "crash" },
    ]);
  });

  test.each([
    [{ findings: [] }],
    [["x"]],
    [[{ file: "", line: 1, severity: "minor", text: "t" }]],
    [[{ file: "a", line: 1.5, severity: "minor", text: "t" }]],
    [[{ file: "a", line: 1, severity: "critical", text: "t" }]],
    [[{ file: "a", line: 1, severity: "minor" }]],
  ])("rejects %j", (value) => {
    expect(typeof parseFindings(value)).toBe("string");
  });
});

describe("a verdict's UI checks", () => {
  const passed: UiCheck = { check: "the cart shows the total", result: "passed", detail: "12.50 shown" };
  const failed: UiCheck = { check: "checkout opens", result: "failed", screenshot: "/reviews/screenshots/t1-round-1/1.jpg" };
  const notChecked: UiCheck = { check: "login", result: "not_checked" };
  const failedWithoutScreenshot = { check: "checkout opens", result: "failed", screenshot: " " };

  test("are parsed with the verdict's findings", () => {
    const uiChecks = [passed, failed, notChecked];
    expect(parseVerdict({ findings: [], ui_checks: uiChecks })).toEqual({ findings: [], uiChecks });
  });

  test("a failed check without a screenshot makes the verdict malformed", () => {
    const malformed = { findings: [], ui_checks: [failedWithoutScreenshot] };
    expect(typeof parseVerdict(malformed)).toBe("string");
  });
});

const THREAD_TEST_TIMEOUT_MS = 60_000;
const REVIEWER = { tier: "small", model: "test/reviewer", thinking: null } as const;
/** The model the fake Pi engine of `agents.isolated()` offers. */
const FAKE_PI_REVIEWER = { ...REVIEWER, model: "fake/echo" } as const;
const FINDING: Finding = { file: "x.txt", line: 1, severity: "major", text: "x is wrong" };

describe("role children in reading folders, as threads", () => {
  let repo: string;
  beforeEach(() => {
    process.env.FACTORY_READING_FOLDERS = "4";
    repo = makeRepo(true, "repo");
  });

  const head = () => git(repo, "rev-parse", "HEAD");
  const slotRequest = (owner: SlotOwner = { kind: "wave", id: "w1" }, cancelled = () => false, session?: { dir: string; id: string }) => ({ repo, commit: head(), owner, child: false, session, cancelled });
  const reviewerLaunch = (slot: PiSlot, overrides: Partial<ReviewerLaunch> = {}): ReviewerLaunch => ({
    slot,
    dir: join(caseDir, "reviews"),
    sessionId: "wave-session",
    agentRole: "reviewer",
    handle: "reviewer:w1",
    caller: { kind: "wave", id: "w1" },
    agent: REVIEWER,
    rolePrompt: "Be strict.",
    prompt: "review it",
    base: head(),
    diff: { paths: ["a.txt"], patch: "diff --git a/a.txt b/a.txt\n" },
    changed: ["a.txt"],
    diffName: "round-1",
    log: () => {},
    cancelled: () => false,
    ...overrides,
  });

  test(
    "a verdict the factory refuses goes back to the thread, whose corrected one is the review's",
    async () => {
      agents.isolated();
      const refused = { findings: [], ui_checks: [{ check: "checkout opens", result: "failed" }] };
      // The correction turn has no directive: its echo is no verdict, so the thread is asked outside the conversation.
      const prompt = fakePiPrompt(outsideReply(JSON.stringify({ findings: [FINDING] })), reply(JSON.stringify(refused)));
      const logged: string[] = [];
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt, log: (text) => logged.push(text) })));
      expect(run).toMatchObject({ status: "ok", findings: [FINDING] });
      expect(logged.some((line) => line.includes("answer was refused"))).toBe(true);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a session goes on in another slot when its last one is held, under its folder",
    async () => {
      const launch = (slot: PiSlot) => runReviewer(reviewerLaunch(slot));
      const session = { dir: join(caseDir, "reviews"), id: "wave-session" };
      let slotA = "";
      await withRoleSlot(slotRequest(undefined, undefined, session), async (slot) => {
        slotA = slot.dir;
        return await launch(slot);
      });
      const holder = (await acquireReadingFolder({ repo, commit: head(), owner: { kind: "wave", id: "other" }, stop: () => false }))!;
      expect(holder.slot.dir).toBe(slotA);

      let slotB = "";
      let promptFolder = "";
      const run = await withRoleSlot(slotRequest(undefined, undefined, session), async (slot, folder) => {
        slotB = slot.dir;
        promptFolder = folder;
        return await launch(slot);
      });
      await holder.release();

      expect(slotB).not.toBe(slotA);
      expect(run).toMatchObject({ status: "ok" });
      expect(promptFolder).toBe(sessionFolder(session));
      expect(await lastSlotDir(session)).toBe(slotB);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a cancel aborts a held run: the run ends cancelled, the review aborted",
    async () => {
      process.env.FAKE_REVIEW_GATE = join(caseDir, "never");
      let isCancelled = false;
      const cancelled = () => isCancelled;
      await withRoleSlot(slotRequest(undefined, cancelled), async (slot) => {
        const started = Date.now();
        setTimeout(() => (isCancelled = true), 300);
        const run = await runRoleChild("reviewer", { ...reviewerLaunch(slot), cancelled });
        expect(run?.end.kind).toBe("cancelled");
        expect(Date.now() - started).toBeLessThan(10_000);

        isCancelled = false;
        setTimeout(() => (isCancelled = true), 300);
        expect(await runReviewer(reviewerLaunch(slot, { cancelled }))).toMatchObject({ status: "aborted", findings: [] });
      });
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a finding that claims a file unchanged is checked against the changed paths",
    async () => {
      agents.isolated();
      const claim = { file: "x.txt", line: null, severity: "major", text: "x.txt is unchanged", unchanged: true };
      const prompt = fakePiPrompt(reply(JSON.stringify({ findings: [claim] })));
      const cases = [
        { changed: ["a.txt", "x.txt"], severity: "minor", checked: true },
        { changed: ["a.txt"], severity: "major", checked: false },
      ];
      for (const { changed, severity, checked } of cases) {
        const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt, changed })));
        expect(run?.findings).toHaveLength(1);
        expect(run?.findings[0]).toMatchObject({ file: "x.txt", severity, unchanged: true });
        expect(run?.findings[0].text.includes("checked:")).toBe(checked);
      }
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a rate-limited run runs again in the same thread and slot",
    async () => {
      process.env.FACTORY_RATE_LIMIT_WAIT_MS = "1";
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { values: { FAKE_RATE_LIMIT: "1" } })));
      expect(run).toMatchObject({ status: "ok", sessionId: "wave-session" });
      const thread = await sessionThread({ dir: join(caseDir, "reviews"), id: "wave-session" });
      expect(noted<{ sessionId: string }>("rate_limited").map((call) => call.sessionId)).toEqual([thread!]);
    },
    THREAD_TEST_TIMEOUT_MS,
  );
});

describe("reviewPatch", () => {
  const fileSection = (path: string, lineCount: number): string =>
    `diff --git a/${path} b/${path}\n${Array.from({ length: lineCount - 1 }, (_, index) => `+line ${index}`).join("\n")}\n`;

  test("names the cut file with its left-out lines and every later file, uncapped", () => {
    const first = fileSection("one.ts", 5);
    const second = fileSection("two.ts", 10);
    const patch = first + second + fileSection("three.ts", 4);
    const paths = ["one.ts", "two.ts", "three.ts"];
    expect(reviewPatch({ paths, patch }, patch.length)).not.toContain("TRUNCATED");

    const cutAfterTwoLinesOfSecond = first.length + second.split("\n").slice(0, 2).join("\n").length + 1;
    const cut = reviewPatch({ paths, patch }, cutAfterTwoLinesOfSecond);
    const marker = cut.slice(cut.indexOf("TRUNCATED"));
    expect(marker).toContain("two.ts (8 of its 10 lines");
    expect(marker).toContain("three.ts (4 lines)");
    expect(marker).not.toContain("one.ts");

    const many = Array.from({ length: 510 }, (_, index) => `f${index}.ts`);
    const manyCut = reviewPatch({ paths: many, patch: many.map((path) => fileSection(path, 2)).join("") }, 10);
    for (const path of many) expect(manyCut.slice(manyCut.indexOf("TRUNCATED"))).toContain(`- ${path} (`);
  });
});
