/** A review (`reviewer.ts`): the verdict it hands over, the patch it reads, and its run as a thread in a reading folder. */
import { beforeEach, describe, expect, test } from "bun:test";
import { join } from "node:path";
import { git, noted } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, useCoreFixture } from "./core-test-kit.ts";
import type { PiSlot, SlotOwner } from "../pool/pi-slots.ts";
import { acquireReadingFolder } from "../pool/reading-folders.ts";
import { handOverRefusals } from "../agents/hand-over.ts";
import { runRoleChild, withRoleSlot } from "../agents/role-child.ts";
import { checkSubmitVerdict, reviewPatch, runReviewer, type ReviewerLaunch } from "./reviewer.ts";
import { lastSlotDir, sessionFolder } from "../base/session-move.ts";
import type { FindingToSettle, SubmitVerdict } from "agent-definitions/contracts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { callServerTool, fakePiPrompt, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { sessionThread } from "../agents/agent-runs.ts";

const agents = useInProcessAgents();
useCoreFixture();

const THREAD_TEST_TIMEOUT_MS = 60_000;
const REVIEWER = { tier: "small", model: "test/reviewer", thinking: null } as const;
/** The model the fake Pi engine of `agents.isolated()` offers. */
const FAKE_PI_REVIEWER = { ...REVIEWER, model: "fake/echo" } as const;
const FINDING: SubmitVerdict["findings"][number] = { file: "x.txt", line: 1, severity: "high", claim: "x is wrong", failing_scenario: "reading x fails", fix: "correct x" };
const submitVerdict = (verdict: SubmitVerdict): string => callServerTool("factory", "submit_verdict", verdict);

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
    earlier: [],
    diffName: "round-1",
    log: () => {},
    cancelled: () => false,
    ...overrides,
  });

  test(
    "a verdict with a failed UI check without a screenshot is refused by the tool, the corrected call is the review's verdict",
    async () => {
      agents.isolated();
      const failed = { check: "checkout opens", result: "failed" } as const;
      const prompt = fakePiPrompt(
        submitVerdict({ findings: [], ui_checks: [{ ...failed, screenshot: " " }] }),
        submitVerdict({ findings: [FINDING], ui_checks: [{ ...failed, screenshot: "/shots/1.jpg" }] }),
      );
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt })));
      expect(run).toMatchObject({ status: "ok", findings: [FINDING], uiChecks: [{ ...failed, screenshot: "/shots/1.jpg" }] });
      expect(await handOverRefusals({ dir: join(caseDir, "reviews"), id: "wave-session" })).toEqual({ malformed: 0, refused: 1 });
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test.each([
    { fault: "a rejecting finding without a failing scenario", finding: { ...FINDING, failing_scenario: " " }, place: "findings.0.failing_scenario" },
    { fault: "a finding with a blank fix", finding: { ...FINDING, severity: "medium" as const, fix: " " }, place: "findings.0.fix" },
  ])("$fault is refused with its place", async ({ finding, place }) => {
    const check = async () => await checkSubmitVerdict({ findings: [finding] }, { values: {}, given: null });
    await expect(check()).rejects.toThrow(place);
  });

  const settles = (...ids: string[]): SubmitVerdict["earlier"] => ids.map((finding) => ({ finding, is_settled: true, reason: "fixed" }));

  test.each([
    { fault: "leaves out", earlier: settles("first-id") },
    { fault: "leaves out all of", earlier: undefined },
    { fault: "repeats", earlier: settles("first-id", "second-id", "second-id") },
    { fault: "invents", earlier: settles("first-id", "second-id", "third-id") },
  ])("a verdict that $fault the given earlier ids is refused with the valid ones", async ({ earlier }) => {
    const verdictOn = (named: SubmitVerdict["earlier"]) => async () => await checkSubmitVerdict({ findings: [], earlier: named }, { values: {}, given: { earlier: ["first-id", "second-id"] } });
    await expect(verdictOn(earlier)()).rejects.toThrow("first-id, second-id");
    await verdictOn(settles("second-id", "first-id"))();
  });

  test(
    "an unsettled earlier finding stays among the findings with its old id, a settled one and one closed by a ruling do not",
    async () => {
      agents.isolated();
      const earlierFinding = (id: string) => ({ id, file: "x.txt", line: 1, severity: FINDING.severity, claim: `the claim of ${id}`, failing_scenario: "reading x fails", fix: "correct x" });
      const earlier: FindingToSettle[] = [
        { finding: earlierFinding("open-id"), answer: "fixed", reason: "x reads now", ruling: null },
        { finding: earlierFinding("settled-id"), answer: null, reason: null, ruling: null },
        { finding: earlierFinding("waived-id"), answer: "rejected", reason: "wanted", ruling: { must_fix: false, reason: "wanted" } },
      ];
      const said = [
        { finding: "open-id", is_settled: false, reason: "x still fails" },
        { finding: "settled-id", is_settled: true, reason: "x is gone" },
      ];
      const prompt = fakePiPrompt(submitVerdict({ findings: [FINDING], earlier: said }));
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt, earlier })));
      expect(run).toMatchObject({ status: "ok", earlier: said });
      expect(run?.findings).toMatchObject([FINDING, earlierFinding("open-id")]);
      expect(run?.findings).toHaveLength(2);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "claim, scenario and fix arrive in the finding, and a medium one needs no scenario",
    async () => {
      agents.isolated();
      const medium = { file: "x.txt", line: null, severity: "medium", claim: "style", fix: "restyle x" } as const;
      const prompt = fakePiPrompt(submitVerdict({ findings: [FINDING, medium] }));
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt })));
      expect(run?.findings).toMatchObject([FINDING, { ...medium, failing_scenario: null }]);
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a review whose settled run hands over nothing, also when asked again, is malformed",
    async () => {
      agents.isolated();
      // The turn that asks again has no directive: the fake only echoes it.
      const prompt = fakePiPrompt(reply("no verdict"));
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt })));
      expect(run).toMatchObject({ status: "malformed", findings: [], uiChecks: [] });
    },
    THREAD_TEST_TIMEOUT_MS,
  );

  test(
    "a review keeps a screenshot only for a failed check, no blank detail and no blank report",
    async () => {
      agents.isolated();
      const passed = { check: "the cart shows the total", result: "passed" } as const;
      const notChecked = { check: "login", result: "not_checked", detail: "no account" } as const;
      const prompt = fakePiPrompt(submitVerdict({ findings: [], report: " ", ui_checks: [{ ...passed, screenshot: "/shots/1.jpg", detail: " " }, notChecked] }));
      const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt })));
      expect(run?.uiChecks).toStrictEqual([passed, notChecked]);
      expect(run).not.toHaveProperty("report");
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
      const prompt = fakePiPrompt(submitVerdict({ findings: [{ ...FINDING, line: null, claim: "x.txt is unchanged", unchanged: true }] }));
      const cases = [
        { changed: ["a.txt", "x.txt"], severity: "medium", checked: true },
        { changed: ["a.txt"], severity: "high", checked: false },
      ];
      for (const { changed, severity, checked } of cases) {
        const run = await withRoleSlot(slotRequest(), (slot) => runReviewer(reviewerLaunch(slot, { agent: FAKE_PI_REVIEWER, prompt, changed })));
        expect(run?.findings).toHaveLength(1);
        expect(run?.findings[0]).toMatchObject({ file: "x.txt", severity, unchanged: true });
        expect(run?.findings[0].id).toMatch(/\S/);
        expect(run?.findings[0].claim.includes("checked:")).toBe(checked);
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
