/** A read-only role child (`role-child.ts`): its folder, rerun, context and run facts, with the thread agents of `in-process-agents-test-kit.ts` and the fake Pi engine. */
import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { EngineError } from "harness-bridge";
import { git, noted, playQuota, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import type { RunEnd } from "../pool/launch-record.ts";
import { failingTurn, fakePiPrompt, recoveredError, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { acquireSlot, lookPiSlots, type PiSlot, type SlotOwner } from "../pool/pi-slots.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import { contextPart, readAgentContexts } from "./agent-contexts.ts";
import { notedWaitEnd } from "./rate-limit-wait.ts";
import { runRoleChild, withRoleSlot, type RoleLaunch } from "./role-child.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { readPromptText, readRunFacts } from "../base/run-facts.ts";
import { AGENT_TOOLS } from "../actions/agent-tools.ts";
import { sessionThreads } from "./agent-runs.ts";
import { agentEngine } from "../base/engine.ts";
import { DEFAULT_CATEGORIES, FACTORY_CATEGORIES } from "memory-store/report-finding";
import { readThreadRecord } from "./tool-server.ts";
import { loadThreadRole } from "./thread-agent.ts";
import { startThread } from "./thread-launch.ts";
import { ROLES, type RoleRow } from "./agent-roles.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

const agents = useInProcessAgents();
useCoreFixture();

const HOST_TEST_TIMEOUT_MS = 60_000;
const REVIEWER = { tier: "small", model: "test/reviewer", thinking: null } as const;

describe("role children in reading folders", () => {
  let repo: string;
  beforeEach(() => {
    process.env.FACTORY_READING_FOLDERS = "4";
    repo = makeRepo(true, "repo");
  });

  const head = () => git(repo, "rev-parse", "HEAD");
  const slotRequest = (owner: SlotOwner = { kind: "wave", id: "w1" }, cancelled = () => false, session?: { dir: string; id: string }) => ({ repo, commit: head(), owner, child: false, session, cancelled });
  const roleLaunch = (slot: PiSlot, overrides: Partial<RoleLaunch> = {}): RoleLaunch => ({
    slot,
    dir: join(caseDir, "reviews"),
    sessionId: "wave-session",
    agentRole: "reviewer",
    handle: "reviewer:w1",
    caller: { kind: "wave", id: "w1" },
    agent: REVIEWER,
    rolePrompt: "Be strict.",
    prompt: "review it",
    log: () => {},
    cancelled: () => false,
    ...overrides,
  });

  test(
    "works in a reading folder at the asked commit with every pi-slot held; its slot_wait counts its own folder against the cap",
    async () => {
      setMachine({ agentSlots: 1 });
      const asked = head();
      git(repo, "commit", "--quiet", "--allow-empty", "-m", "later");
      const owner = { kind: "wave" as const, id: "w1" };
      const coder = (await acquireSlot({ repo, checkout: { commit: asked }, owner: { kind: "task", id: "t1" }, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
      const otherReader = (await acquireReadingFolder({ repo, commit: asked, owner: { kind: "plan", id: "p1" }, stop: () => false }))!;
      try {
        await withRoleSlot({ ...slotRequest(owner), commit: asked }, async (slot) => {
          expect(git(slot.dir, "rev-parse", "HEAD")).toBe(asked);
          expect((await lookReadingFolders()).slots).toContainEqual(expect.objectContaining({ slot, owner }));
          expect((await lookPiSlots()).slots.map((entry) => entry.owner)).toEqual([coder.owner]);
          await runRoleChild("reviewer", roleLaunch(slot));
        });
      } finally {
        await otherReader.release();
        await coder.release();
      }
      const { spans } = await readRunFacts({ wave: "w1" });
      expect(spans.filter((span) => span.kind === "slot_wait")).toMatchObject([{ agent: "reviewer:w1", folders: { inUse: 2, cap: 4 } }]);
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test("a session's next run gets its last folder back while another one is free too", async () => {
    // Without a preference both sessions would get the same one of the two free folders.
    const requestOf = (id: string) => slotRequest(undefined, undefined, { dir: join(caseDir, "reviews"), id });
    const lastFolders = await withRoleSlot(requestOf("session-a"), (a) => withRoleSlot(requestOf("session-b"), async (b) => [a.dir, b.dir]));
    const nextFolders = [];
    for (const id of ["session-a", "session-b"]) nextFolders.push(await withRoleSlot(requestOf(id), async (slot) => slot.dir));
    expect(nextFolders).toEqual(lastFolders!);
  });

  test("an app claimed from the session's folder serves the reading folder and is freed with it", async () => {
    const pool = 'echo "$0 $4" >> calls; echo "{\\"url\\": \\"http://127.0.0.1:1/\\"}"';
    writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ app_slots: ["sh", "-c", pool], preview: { apps: { main: { description: "The app" } } } }));
    git(repo, "commit", "--quiet", "--all", "-m", "apps");
    const appTool = AGENT_TOOLS.find((tool) => tool.name === "app")!;
    const session = { dir: join(caseDir, "reviews"), id: "wave-session" };
    const poolCalls = () => readFileSync(join(repo, "calls"), "utf8").trim().split("\n");

    const folder = await withRoleSlot(slotRequest(undefined, undefined, session), async (slot, sessionFolder) => {
      const claimed = await appTool.execute({ action: "claim" }, { cwd: sessionFolder, sessionId: session.id, signal: new AbortController().signal });
      expect(claimed).toMatchObject({ isError: false, text: expect.stringContaining("http://127.0.0.1:1/") });
      expect(poolCalls()).toEqual([`claim ${slot.dir}`]);
      return slot.dir;
    });

    expect(poolCalls()).toEqual([`claim ${folder}`, `release ${folder}`]);
  });

  test("releases the lease whether the run throws or settles", async () => {
    const thrower = { kind: "wave" as const, id: "throws" };
    const settler = { kind: "plan" as const, id: "settles" };
    expect(await withRoleSlot(slotRequest(thrower), async () => Promise.reject(new Error("boom"))).catch((error: Error) => error.message)).toBe("boom");
    expect(await withRoleSlot(slotRequest(settler), async () => "done")).toBe("done");
    expect((await lookReadingFolders()).slots.map((entry) => entry.owner)).toEqual([null]);
  });

  test(
    "a branch merged during a run is no edit of the role child, and the put-back of its edited folder leaves the branch at the merged commit",
    async () => {
      git(repo, "branch", "B");
      const gate = join(caseDir, "gate");
      process.env.FAKE_REVIEW_GATE = gate;
      const merged = git(repo, "commit-tree", `${head()}^{tree}`, "-p", head(), "-m", "merged");
      const run = await withRoleSlot({ ...slotRequest(), commit: git(repo, "rev-parse", "B") }, async (slot) => {
        const running = runRoleChild("reviewer", roleLaunch(slot));
        await until(() => noted("reviewing").length > 0);
        git(repo, "update-ref", "refs/heads/B", merged);
        writeFileSync(join(slot.dir, "edited.txt"), "edit");
        writeFileSync(gate, "");
        return await running;
      });
      expect(git(repo, "rev-parse", "B")).toBe(merged);
      expect(run).toMatchObject({ end: { kind: "settled" }, handoff: null, edited: ["edited.txt"] });
    },
    HOST_TEST_TIMEOUT_MS,
  );

  const OVERLOADED = '529 {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}';

  test.each<{ name: string; turn: string; end: RunEnd }>([
    { name: "a run that ends on a provider error is failed with its message", turn: failingTurn(OVERLOADED), end: { kind: "failed", error: OVERLOADED } },
    { name: "a run that recovered after a provider error is settled", turn: `${recoveredError(OVERLOADED)}${reply("done")}`, end: { kind: "settled", error: null } },
  ])(
    "$name",
    async ({ turn, end }) => {
      agents.isolated();
      const agent = { ...REVIEWER, model: "fake/echo" };
      const launch = (slot: PiSlot) => roleLaunch(slot, { agentRole: "committer", agent, prompt: fakePiPrompt(turn) });
      const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("committer", launch(slot)));
      expect(run?.end).toEqual(end);
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test(
    "the thread of a role without a factory tool is hidden",
    async () => {
      agents.isolated();
      const launch = (slot: PiSlot) => roleLaunch(slot, { agentRole: "committer", agent: { ...REVIEWER, model: "fake/echo" }, prompt: fakePiPrompt(reply("done")) });
      await withRoleSlot(slotRequest(), (slot) => runRoleChild("committer", launch(slot)));
      const threads = await sessionThreads({ dir: join(caseDir, "reviews"), id: "wave-session" });
      expect(threads).toHaveLength(1);
      const engine = await agentEngine(() => {});
      expect((await engine.getSession(threads[0]!)).visibility).toBe("hidden");
    },
    HOST_TEST_TIMEOUT_MS,
  );

  /** Runs a reviewer whose first `rejections` starts meet an engine service too old for them. */
  const runOnOutdatedEngine = async (rejections: number, overrides: Partial<RoleLaunch>) => {
    const createSession = spyOn(await agentEngine(() => {}), "createSession");
    for (let rejection = 0; rejection < rejections; rejection++) createSession.mockRejectedValueOnce(new EngineError("outdated", "no such method"));
    try {
      const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, overrides)));
      return { run, threads: await sessionThreads({ dir: join(caseDir, "reviews"), id: "wave-session" }) };
    } finally {
      createSession.mockRestore();
    }
  };

  test("a start the engine rejects as outdated is tried again and runs to its end, the wait told once", async () => {
    process.env.FACTORY_OUTDATED_ENGINE_RETRY_MS = "1";
    const log: string[] = [];
    const { run, threads } = await runOnOutdatedEngine(2, { log: (line) => log.push(line) });
    expect(run?.end).toEqual({ kind: "settled", error: null });
    expect(threads).toHaveLength(1);
    expect(log).toHaveLength(1);
  });

  test("a cancel while a start waits for a newer engine ends the run as cancelled, without a session", async () => {
    let isCancelled = false;
    const { run, threads } = await runOnOutdatedEngine(1, { log: () => (isCancelled = true), cancelled: () => isCancelled });
    expect(run?.end).toEqual({ kind: "cancelled", error: null });
    expect(threads).toEqual([]);
  });

  const commitCategories = () => {
    writeFileSync(join(repo, "factory.yaml"), "categories_findings:\n  correctness: A result is wrong.\n");
    git(repo, "commit", "--quiet", "-am", "categories");
  };

  /** The finding categories in the record of the one thread an orchestrator run started. */
  const launchedCategories = async () => {
    await withRoleSlot(slotRequest(), (slot) => runRoleChild("orchestrator", roleLaunch(slot, { agentRole: "orchestrator" })));
    const [thread] = await sessionThreads({ dir: join(caseDir, "reviews"), id: "wave-session" });
    return (await readThreadRecord(thread!))?.findingCategories;
  };

  test("a launched agent's thread record holds the default categories with friction", async () => {
    expect(await launchedCategories()).toEqual({ ...DEFAULT_CATEGORIES, ...FACTORY_CATEGORIES });
  });

  test("the repository's categories replace the defaults in the thread record", async () => {
    commitCategories();
    expect(await launchedCategories()).toEqual({ correctness: "A result is wrong." });
  });

  const reviewerRow: RoleRow = ROLES.reviewer;
  afterEach(() => delete reviewerRow.findingCategories);

  /** A reviewer thread whose row of `ROLES` declares `categories`, which none of the factory's does. */
  const startWithRoleCategories = async (categories: Record<string, string>) => {
    reviewerRow.findingCategories = categories;
    return startThread(await agentEngine(() => {}), {
      roleFile: await loadThreadRole("reviewer"),
      agentRole: "reviewer",
      agent: REVIEWER,
      systemPrompt: "",
      message: "review it",
      title: "reviewer:w1",
      session: { dir: join(caseDir, "reviews"), id: "wave-session" },
      record: { role: "reviewer", systemPrompt: "", values: {}, startedAt: Date.now(), workspace: repo },
      hooks: {},
      onEngineWait: () => {},
      cancelled: () => false,
    });
  };

  test("the thread record holds the repository's categories with its role's", async () => {
    commitCategories();
    const run = await startWithRoleCategories({ style: "Code reads badly." });
    const record = await readThreadRecord(run!.session.id);
    await run!.handoff.catch(() => {});
    expect(record?.findingCategories).toEqual({ correctness: "A result is wrong.", style: "Code reads badly." });
  });

  test("a category of both the repository and the role fails the launch, naming it", async () => {
    commitCategories();
    await expect(startWithRoleCategories({ correctness: "Again." })).rejects.toThrow('"correctness"');
  });

  test("a thread that cannot start is a failed run with the reason", async () => {
    const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, { values: { FAKE_PI_EXIT: "1" } })));
    expect(run).toMatchObject({ end: { kind: "failed", error: "the played agent exits at once" }, handoff: null, edited: [] });
  });

  test(
    "records each run's context: composed parts on a new session, the kept system prompt file and the message on a resume",
    async () => {
      const dir = join(caseDir, "reviews");
      const systemPromptFile = join(dir, "system-prompt.md");
      const promptParts = [contextPart("instruction", "input", false, "## Do\n\nreview it"), contextPart("gates", "input", false, "all passed")];
      const composedPrompt = promptParts.map((part) => part.text).join("\n\n");
      await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", { ...roleLaunch(slot), prompt: composedPrompt, promptParts }));
      const systemPrompt = readFileSync(systemPromptFile, "utf8");
      expect(systemPrompt).toContain("Be strict.");
      writeFileSync(systemPromptFile, "KEPT");
      await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, { prompt: "go on", rolePrompt: "Be lenient." })));
      expect(readFileSync(systemPromptFile, "utf8")).toBe("KEPT");
      const [first, second] = await readAgentContexts({ dir, id: "wave-session" });
      const stable = (parts: typeof promptParts) => parts.filter((part) => part.stable);
      const volatile = (parts: typeof promptParts) => parts.filter((part) => !part.stable);
      expect(stable(first.parts).map((part) => part.text).join("\n\n")).toBe(systemPrompt);
      expect(volatile(first.parts)).toEqual(promptParts);
      expect(first.cacheShare).toBe(5 / 106);
      expect(stable(second.parts).map(({ name, text }) => ({ name, text }))).toEqual([{ name: "system-prompt.md", text: "KEPT" }]);
      expect(volatile(second.parts).map(({ name, text }) => ({ name, text }))).toEqual([{ name: "message", text: "go on" }]);
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test(
    "notes the end of a wait that quota ended early, so the agent does not seem silent since before it",
    async () => {
      process.env.FAKE_RATE_LIMIT = "1";
      process.env.FACTORY_RATE_LIMIT_WAIT_MS = "10";
      const reportOf = (usedPercent: number) => ({ reports: [{ provider: "test", limits: [{ window: "5h", usedPercent, resetsAt: new Date(Date.now() + 3 * 3_600_000).toISOString() }] }] });
      let quota = playQuota(reportOf(100));
      const startedAt = Date.now();
      let waited: { dir: string; id: string } | undefined;
      try {
        const run = await withRoleSlot(slotRequest(), async (slot) => {
          const log = () => {
            quota.mockRestore();
            quota = playQuota(reportOf(4));
          };
          const launch = roleLaunch(slot, { log });
          waited = { dir: launch.dir, id: launch.sessionId };
          return runRoleChild("reviewer", launch);
        });
        expect(run).not.toBeNull();
        const noted = await notedWaitEnd(waited!);
        expect(noted).toBeGreaterThanOrEqual(startedAt);
        expect(noted).toBeLessThanOrEqual(Date.now());
      } finally {
        quota.mockRestore();
        delete process.env.FACTORY_RATE_LIMIT_WAIT_MS;
      }
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test(
    "waits for the reset of its used-up limit, in one log line with the time, until it is cancelled",
    async () => {
      process.env.FAKE_RATE_LIMIT = "1";
      const resetsAt = new Date(Date.now() + 3 * 3_600_000).toISOString();
      const quota = playQuota({ reports: [{ provider: "test", limits: [{ window: "5h", usedPercent: 100, resetsAt }] }] });
      try {
        const logged: string[] = [];
        let waiting: { dir: string; id: string } | undefined;
        const run = await withRoleSlot(slotRequest(), async (slot) => {
          const launch = roleLaunch(slot, { log: (line) => logged.push(line), cancelled: () => logged.length > 0 });
          waiting = { dir: launch.dir, id: launch.sessionId };
          return runRoleChild("reviewer", launch);
        });
        expect(run).toBeNull();
        expect(await notedWaitEnd(waiting!)).toBeNull();
        expect(logged).toEqual([expect.stringMatching(/hit a rate limit .* resumes at \d{4}-\d\d-\d\d \d\d:\d\d/)]);
      } finally {
        quota.mockRestore();
      }
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test(
    "records each run's launch facts: parts by kind, slot wait, agent time and the provider's trouble",
    async () => {
      process.env.FAKE_RATE_LIMIT = "1";
      process.env.FACTORY_RATE_LIMIT_WAIT_MS = "1";
      const promptParts = [contextPart("mapIndex", "input", false, "the index"), contextPart("contracts", "input", false, "the contract"), contextPart("request", "input", false, "review it")];
      const prompt = promptParts.map((part) => part.text).join("\n\n");
      await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", { ...roleLaunch(slot), prompt, promptParts, values: { FACTORY_REVIEW_PLAN: "p1" } }));
      const facts = await readRunFacts({ wave: "w1" });

      const [limited, retried] = facts.launches;
      expect(facts.launches).toHaveLength(2);
      expect(limited).toMatchObject({ agent: "reviewer:w1", role: "reviewer", wave: "w1", plan: "p1", session: "wave-session", provider: "test", model: "reviewer", tier: "small", thinking: null });
      expect(limited.chars).toMatchObject({ map: "the index".length, contracts: "the contract".length, brief: "review it".length, other: 0 });
      const [recorded] = await readAgentContexts({ dir: join(caseDir, "reviews"), id: "wave-session" });
      const systemChars = recorded.parts.filter((part) => part.stable).reduce((sum, part) => sum + part.chars, 0);
      expect(limited.chars.systemPrompt).toBe(systemChars);
      const requestPart = limited.parts.find((part) => part.name === "request");
      expect(await readPromptText(requestPart!.hash)).toBe("review it");

      const spans = facts.spans.map(({ kind, agent }) => ({ kind, agent }));
      expect(spans).toContainEqual({ kind: "slot_wait", agent: "reviewer:w1" });
      expect(spans.filter((span) => span.kind === "agent")).toHaveLength(2);
      const kinds = facts.providerEvents.map((event) => event.kind).sort();
      expect(kinds).toEqual(["rate_limit", "stop_reason"]);
      expect(facts.providerEvents.every((event) => event.agent === "reviewer:w1" && event.at >= limited.at && event.at <= retried.at)).toBe(true);
    },
    HOST_TEST_TIMEOUT_MS,
  );
});
