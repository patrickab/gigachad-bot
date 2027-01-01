/** A read-only role child (`role-child.ts`): its folder, rerun, context and run facts, with the thread agents of `in-process-agents-test-kit.ts` and the fake Pi engine. */
import { afterEach, beforeEach, describe, expect, spyOn, test } from "bun:test";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { ARCHITECT_DONE, SUBMIT_REPORT, type ArchitectDone } from "agent-definitions/contracts";
import { EngineError, type Engine, type Json, type SessionId, type TranscriptItem, type TurnId, type TurnResult } from "harness-bridge";
import { FactoryError } from "../base/util.ts";
import { git, noted, playQuota, until } from "../base/base-test-kit.ts";
import { caseDir, makeRepo, setMachine, useCoreFixture } from "../task/core-test-kit.ts";
import type { RunEnd } from "../pool/launch-record.ts";
import { failingTurn, fakePiPrompt, recoveredError, reply } from "../../../harness-bridge/test/support/fakePi.ts";
import { acquireSlot, lookPiSlots, type PiSlot, type SlotOwner } from "../pool/pi-slots.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import { contextPart, readAgentContexts } from "./agent-contexts.ts";
import { notedWaitEnd, RATE_LIMIT_RERUN_MESSAGE } from "./rate-limit-wait.ts";
import { runRoleChild, withRoleSlot, type RoleHandOver, type RoleLaunch } from "./role-child.ts";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { AGENT_TOOLS } from "../actions/agent-tools.ts";
import { sessionThreads } from "./agent-runs.ts";
import { agentEngine } from "../base/engine.ts";
import { DEFAULT_CATEGORIES, FACTORY_CATEGORIES } from "memory-store/report-finding";
import { readThreadRecord } from "./tool-server.ts";
import { loadThreadRole } from "./thread-agent.ts";
import { startThread, writeThreadRecord } from "./thread-launch.ts";
import { ROLES, type RoleRow } from "./agent-roles.ts";
import { callHandOverTool, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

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
      process.env.FACTORY_FAKE_REVIEW_GATE = gate;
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
      expect(run).toMatchObject({ end: { kind: "settled" }, edited: ["edited.txt"] });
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
      const launch = (slot: PiSlot) => roleLaunch(slot, { agentRole: "scout", agent, prompt: fakePiPrompt(turn) });
      const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("scout", launch(slot)));
      expect(run?.end).toEqual(end);
    },
    HOST_TEST_TIMEOUT_MS,
  );

  test(
    "the thread of a role without a factory tool is hidden",
    async () => {
      agents.isolated();
      const launch = (slot: PiSlot) => roleLaunch(slot, { agentRole: "scout", agent: { ...REVIEWER, model: "fake/echo" }, prompt: fakePiPrompt(reply("done")) });
      await withRoleSlot(slotRequest(), (slot) => runRoleChild("scout", launch(slot)));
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

  test("a start on an engine service newer than this release fails at once and says that a retry helps", async () => {
    const createSession = spyOn(await agentEngine(() => {}), "createSession").mockRejectedValue(new EngineError("client_outdated", "no such method"));
    try {
      const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, {})));
      expect(run?.end).toMatchObject({ kind: "failed", error: expect.stringContaining("a retry starts on the current release") });
      expect(createSession).toHaveBeenCalledTimes(1);
    } finally {
      createSession.mockRestore();
    }
  });

  test("a cancel while a start waits for a newer engine ends the run as cancelled, without a session", async () => {
    let isCancelled = false;
    const { run, threads } = await runOnOutdatedEngine(1, { log: () => (isCancelled = true), cancelled: () => isCancelled });
    expect(run?.end).toEqual({ kind: "cancelled", error: null });
    expect(threads).toEqual([]);
  });

  test("a kept thread the engine cannot look up ends the next run as failed", async () => {
    const launch = (slot: PiSlot) => runRoleChild("orchestrator", roleLaunch(slot, { agentRole: "orchestrator" }));
    await withRoleSlot(slotRequest(), launch);
    const closed = "The connection to the Pi service is closed";
    const getSession = spyOn(await agentEngine(() => {}), "getSession").mockRejectedValueOnce(new EngineError("unavailable", closed));
    try {
      expect((await withRoleSlot(slotRequest(), launch))?.end).toEqual({ kind: "failed", error: closed });
    } finally {
      getSession.mockRestore();
    }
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

  const startRoleThread = async (role: "reviewer" | "architect") =>
    startThread(await agentEngine(() => {}), {
      roleFile: await loadThreadRole(role),
      agentRole: role,
      agent: REVIEWER,
      systemPrompt: "",
      message: "start",
      title: `${role}:w1`,
      session: { dir: join(caseDir, "reviews"), id: "wave-session" },
      record: { role, systemPrompt: "", values: {}, startedAt: Date.now(), workspace: repo },
      hooks: {},
      onEngineWait: () => {},
      cancelled: () => false,
    });

  /** A reviewer thread whose row of `ROLES` declares `categories`, which none of the factory's does. */
  const startWithRoleCategories = async (categories: Record<string, string>) => {
    reviewerRow.findingCategories = categories;
    return startRoleThread("reviewer");
  };

  test("a started thread's record holds the contracts of its granted hand-over tools", async () => {
    const run = await startRoleThread("architect");
    const record = await readThreadRecord(run!.session.id);
    await run!.handoff.catch(() => {});
    expect(record?.contracts?.map(({ name }) => name)).toEqual([ARCHITECT_DONE.name]);
  });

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
    const run = await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, { values: { FACTORY_FAKE_PI_EXIT: "1" } })));
    expect(run).toMatchObject({ end: { kind: "failed", error: "the played agent exits at once" }, edited: [] });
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
      process.env.FACTORY_FAKE_RATE_LIMIT = "1";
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
      process.env.FACTORY_FAKE_RATE_LIMIT = "1";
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

  /** One turn of the played agent: what it hands over, in which order, and the provider's error that breaks it off. */
  type PlayedTurn = { values?: Json[]; error?: string; before?: (folder: string) => void };

  /** Plays `turns` on `thread`; answers the prompts it got. */
  const playTurns = (engine: Engine, thread: SessionId, folder: string, turns: PlayedTurn[]) => {
    const seen = { prompts: [] as string[] };
    const results = new Map<string, TurnResult>();
    const playedItems: TranscriptItem[] = [];
    const { awaitTurn, transcript } = engine;
    const spies = [
      spyOn(engine, "send").mockImplementation(async (_thread, { message }) => {
        const { values = [], error, before } = turns[seen.prompts.length] ?? {};
        seen.prompts.push(message.map((part) => (part.type === "text" ? part.text : "")).join(""));
        const turn = `played-${seen.prompts.length}` as TurnId;
        for (const value of values) await callHandOverTool(ARCHITECT_DONE.name, thread, folder, value);
        before?.(folder);
        playedItems.push({ id: turn, turn, at: new Date().toISOString(), type: "user", content: [{ type: "text", text: seen.prompts.at(-1)! }] });
        results.set(turn, error === undefined ? { status: "completed", usage: null } : { status: "failed", reason: "error", message: error });
        return turn;
      }),
      spyOn(engine, "awaitTurn").mockImplementation(async (turn) => results.get(turn) ?? awaitTurn(turn)),
      spyOn(engine, "transcript").mockImplementation(async (id, options) => {
        const { items } = await transcript(id);
        return { items: [...items, ...playedItems].slice(options?.skip ?? 0), nextCursor: null };
      }),
    ];
    return { seen, end: () => spies.forEach((spy) => spy.mockRestore()) };
  };

  /** A run on a thread that was started with the contract's tool, its turns played. */
  const runHandOver = async (turns: PlayedTurn[], handOver: Partial<RoleHandOver> = {}, overrides: Partial<RoleLaunch> = {}) => {
    const engine = await agentEngine(() => {});
    const session = { dir: join(caseDir, "reviews"), id: "wave-session" };
    const ran = await withRoleSlot(slotRequest(), async (slot) => {
      const launch = roleLaunch(slot, { agentRole: "orchestrator", ...overrides });
      await runRoleChild("orchestrator", { ...launch, cancelled: () => false });
      const [thread] = await sessionThreads(session);
      await writeThreadRecord(thread!, { ...(await readThreadRecord(thread!))!, contracts: [ARCHITECT_DONE] });
      const played = playTurns(engine, thread!, slot.dir, turns);
      try {
        const run = await runRoleChild("orchestrator", { ...launch, handOver: { contract: ARCHITECT_DONE, expect: "required", ...handOver } });
        return { run: run!, ...played.seen };
      } finally {
        played.end();
      }
    });
    const { handOvers } = await readRunFacts({ wave: "w1" });
    return { ...ran!, facts: handOvers };
  };

  const commit = { title: "feat: link the goals", body: "The goals could not wait for each other. A link now orders them." };
  const done = (decision: string): ArchitectDone => ({ decisions: [{ decision, reason: "it holds" }], specifications: [], commit });
  const NOT_COUNTED = { wasMissing: false, malformed: 0, refused: 0 };

  describe("a hand-over by its contract's tool", () => {
    test("an accepted one is applied once and recorded", async () => {
      const applied: unknown[] = [];
      const { run, prompts, facts } = await runHandOver([{ values: [done("first")] }], { apply: (value, id) => void applied.push({ value, id }) });
      expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "accepted", value: done("first") } });
      expect(applied).toEqual([{ value: done("first"), id: expect.any(String) }]);
      expect(prompts).toHaveLength(1);
      expect(facts).toMatchObject([{ agent: "reviewer:w1", role: "orchestrator", wave: "w1", session: "wave-session", path: "tool", expect: "required", outcome: "accepted", ...NOT_COUNTED }]);
    });

    test("a required one that is missing is asked for once, then reported missing", async () => {
      const { run, prompts, facts } = await runHandOver([]);
      expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "missing" } });
      expect(prompts).toHaveLength(2);
      expect(facts).toMatchObject([{ path: "tool", outcome: "missing", ...NOT_COUNTED, wasMissing: true }]);
    });

    test("an optional one that is missing is not asked for", async () => {
      const { run, prompts, facts } = await runHandOver([], { expect: "optional" });
      expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "missing" } });
      expect(prompts).toHaveLength(1);
      expect(facts).toMatchObject([{ path: "tool", expect: "optional", outcome: "missing", ...NOT_COUNTED }]);
    });

    test("one that cannot be applied goes back to the same session, whose next one is applied", async () => {
      const apply = (value: unknown) => {
        if ((value as ArchitectDone).decisions[0]!.decision === "bad") throw new FactoryError("invalid", "the decision is bad");
      };
      const { run, prompts, facts } = await runHandOver([{ values: [done("bad")] }, { values: [done("good")] }], { apply });
      expect(run.handOver).toMatchObject({ kind: "accepted", value: done("good") });
      expect(prompts).toEqual([expect.any(String), expect.stringContaining("the decision is bad")]);
      expect(facts).toMatchObject([{ path: "tool", outcome: "accepted", ...NOT_COUNTED, refused: 1 }]);
    });

    test("the limit of refusals ends the run as refused with the last reason", async () => {
      const apply = () => {
        throw new FactoryError("invalid", "never good enough");
      };
      const turns = Array.from({ length: 5 }, () => ({ values: [done("again")] }));
      const { run, prompts, facts } = await runHandOver(turns, { apply });
      expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "refused", reason: "never good enough" } });
      expect(prompts).toHaveLength(3);
      expect(facts).toMatchObject([{ path: "tool", outcome: "refused", ...NOT_COUNTED, refused: 3 }]);
    });

    test("one that does not fit the contract is refused and counted as malformed", async () => {
      const { run, facts } = await runHandOver([{ values: [{ summary: 1 }] }]);
      expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "refused" } });
      expect(facts).toMatchObject([{ path: "tool", outcome: "refused", ...NOT_COUNTED, malformed: 1 }]);
    });

    test("a run cancelled after it was handed over applies nothing and is not recorded", async () => {
      let isCancelled = false;
      const applied: unknown[] = [];
      const turn = { values: [done("late")], before: () => (isCancelled = true) };
      const { run, facts } = await runHandOver([turn], { apply: (value) => void applied.push(value) }, { cancelled: () => isCancelled });
      expect(run).toMatchObject({ end: { kind: "cancelled" }, handOver: { kind: "missing" } });
      expect({ applied, facts }).toEqual({ applied: [], facts: [] });
    });

    test("a run that changed its folder applies nothing and is not recorded", async () => {
      const applied: unknown[] = [];
      const turn = { values: [done("void")], before: (folder: string) => writeFileSync(join(folder, "edited.txt"), "edit") };
      const { run, prompts, facts } = await runHandOver([turn], { apply: (value) => void applied.push(value) });
      expect(run).toMatchObject({ edited: ["edited.txt"], handOver: { kind: "missing" } });
      expect({ applied, facts, prompts: prompts.length }).toEqual({ applied: [], facts: [], prompts: 1 });
    });
  });

  test("a run that is to hand over on a thread without the contract's tool fails before its turn is sent", async () => {
    const { run, prompts } = await runHandOver([], { contract: SUBMIT_REPORT });
    expect(run).toMatchObject({ end: { kind: "failed", error: expect.stringContaining("submit_report") }, handOver: { kind: "missing" } });
    expect(prompts).toEqual([]);
  });

  const RATE_LIMIT = "429 rate_limit_error";

  test("a turn that breaks off after an accepted call is applied and not run again", async () => {
    process.env.FACTORY_RATE_LIMIT_WAIT_MS = "1";
    const applied: unknown[] = [];
    const { run, prompts, facts } = await runHandOver([{ values: [done("in time")], error: RATE_LIMIT }], { apply: (value) => void applied.push(value) });
    expect(run).toMatchObject({ end: { kind: "settled", error: null }, handOver: { kind: "accepted" } });
    expect({ applied, prompts: prompts.length }).toEqual({ applied: [done("in time")], prompts: 1 });
    expect(facts).toMatchObject([{ outcome: "accepted" }]);
  });

  test("a turn that breaks off before its call runs again within the same opened turn", async () => {
    process.env.FACTORY_RATE_LIMIT_WAIT_MS = "1";
    const { run, prompts, facts } = await runHandOver([{ values: [{ summary: 1 }], error: RATE_LIMIT }, { values: [done("second run")] }]);
    expect(run.handOver).toMatchObject({ kind: "accepted", value: done("second run") });
    expect(prompts).toHaveLength(2);
    expect(facts).toMatchObject([{ outcome: "accepted", ...NOT_COUNTED, malformed: 1 }]);
  });

  test("a call of the thread a dead launcher left running does not count for a one-run role's new turn", async () => {
    const engine = await agentEngine(() => {});
    const session = { dir: join(caseDir, "reviews"), id: "wave-session" };
    const { createSession, interrupt } = engine;
    let isLeftThreadRunning = true;
    const spies: { mockRestore(): void }[] = [];
    const run = await withRoleSlot(slotRequest(), async (slot) => {
      const launch = roleLaunch(slot, { agentRole: "architect", handOver: { contract: ARCHITECT_DONE, expect: "required" } });
      await runRoleChild("architect", launch);
      const [left] = await sessionThreads(session);
      // Its launcher died before it revoked the thread.
      await writeThreadRecord(left!, { role: "architect", systemPrompt: "", values: {}, startedAt: 0, workspace: slot.dir, session, contracts: [ARCHITECT_DONE] });
      spies.push(
        spyOn(engine, "interrupt").mockImplementation(async (thread) => {
          if (thread === left) isLeftThreadRunning = false;
          await interrupt(thread);
        }),
        spyOn(engine, "createSession").mockImplementation(async (input) => {
          if (isLeftThreadRunning) await callHandOverTool(ARCHITECT_DONE.name, left!, slot.dir, done("late"));
          return createSession(input);
        }),
      );
      try {
        return await runRoleChild("architect", launch);
      } finally {
        spies.forEach((spy) => spy.mockRestore());
      }
    });
    expect(run).toMatchObject({ end: { kind: "settled" }, handOver: { kind: "missing" } });
    expect(isLeftThreadRunning).toBe(false);
  });

  /** A reviewer whose first run ends on a rate limit: the messages each thread of its session got. `beforeRerun` runs during the wait. */
  const runRateLimited = async (beforeRerun: (engine: Engine) => void = () => {}) => {
    process.env.FACTORY_FAKE_RATE_LIMIT = "1";
    process.env.FACTORY_RATE_LIMIT_WAIT_MS = "1";
    const engine = await agentEngine(() => {});
    await withRoleSlot(slotRequest(), (slot) => runRoleChild("reviewer", roleLaunch(slot, { log: () => beforeRerun(engine) })));
    const threads = await sessionThreads({ dir: join(caseDir, "reviews"), id: "wave-session" });
    return Promise.all(
      threads.map(async (thread) => {
        const { items } = await engine.transcript(thread);
        return items.flatMap((item) => (item.type === "user" ? item.content.map((part) => (part.type === "text" ? part.text : "")) : []));
      }),
    );
  };

  test("after a rate limit the resumed thread gets the short message, which the rerun's recorded context names", async () => {
    expect(await runRateLimited()).toEqual([["review it", RATE_LIMIT_RERUN_MESSAGE]]);
    const [, rerun] = await readAgentContexts({ dir: join(caseDir, "reviews"), id: "wave-session" });
    const sent = rerun.parts.filter((part) => !part.stable).map(({ name, text }) => ({ name, text }));
    expect(sent).toEqual([{ name: "message", text: RATE_LIMIT_RERUN_MESSAGE }]);
  });

  test("after a rate limit a rerun whose thread the engine no longer has starts a new one with the whole message", async () => {
    let deletion: { mockRestore(): void } | undefined;
    try {
      const messages = await runRateLimited((engine) => {
        deletion = spyOn(engine, "getSession").mockRejectedValueOnce(new EngineError("not_found", "deleted"));
      });
      expect(messages).toEqual([["review it"], ["review it"]]);
    } finally {
      deletion?.mockRestore();
    }
  });

  test(
    "records each run's launch facts: parts by kind, slot wait, agent time and the provider's trouble",
    async () => {
      process.env.FACTORY_FAKE_RATE_LIMIT = "1";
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
      expect(recorded.parts.find((part) => part.name === "request")?.text).toBe("review it");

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
