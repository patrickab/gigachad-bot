// Conformance suite: `list` (order, paging, filters), `archive`, `pin` and visibility (flags in `getSession` and `list`) and
// `search` (finds a session by a word of its turn). Each test runs on sessions in workspaces of its own, so other
// suites' sessions never show in a workspace-filtered list.
import { describe, expect, test } from "bun:test";
import {
  EngineError,
  type AgentDefinition,
  type Cursor,
  type Engine,
  type SessionId,
  type SessionSummary,
} from "harness-bridge";

import { useEngine, useHarnessCapabilities, type ConformanceSubject } from "./subject";

const TEST_TIMEOUT_MS = 60_000;
const SESSIONS_PER_WORKSPACE = 3;
const EMPTY_AGENT: AgentDefinition = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
const UNKNOWN_SESSION = "unknown-session" as SessionId;

export function registerSessionListingSuite(subject: ConformanceSubject): void {
  describe(`${subject.name}: session listing`, () => {
    const engine = useEngine(subject);
    const harnessCapabilities = useHarnessCapabilities(subject, engine);

    async function createSessions(workspace: string, count: number): Promise<SessionSummary[]> {
      const sessions: SessionSummary[] = [];
      for (let index = 0; index < count; index++) {
        const created = await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace,
          title: `Listing ${index}`,
        });
        sessions.push(created);
      }
      return sessions;
    }

    test(
      "list holds the workspace's sessions newest first, each as getSession answers it",
      async () => {
        const workspace = await subject.workspace();
        const created = await createSessions(workspace, SESSIONS_PER_WORKSPACE);

        const page = await engine().list({ workspace });
        expect(page.nextCursor).toBeNull();
        expect(idsOf(page.items).sort()).toEqual(idsOf(created).sort());
        const updatedTimes = page.items.map((session) => Date.parse(session.updatedAt));
        expect(updatedTimes).toEqual([...updatedTimes].sort((first, second) => second - first));
        for (const session of page.items) {
          expect(session).toEqual(await engine().getSession(session.id));
        }
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "list pages with limit and cursor without loss or repeat",
      async () => {
        const workspace = await subject.workspace();
        await createSessions(workspace, SESSIONS_PER_WORKSPACE);

        const unpaged = await engine().list({ workspace });
        const paged = await allPages(engine(), workspace);
        expect(paged.pageSizes.every((size) => size === 1)).toBe(true);
        expect(idsOf(paged.items)).toEqual(idsOf(unpaged.items));
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "list filters by workspace",
      async () => {
        const [workspace, otherWorkspace] = [await subject.workspace(), await subject.workspace()];
        const [inWorkspace] = await createSessions(workspace, 1);
        const [inOtherWorkspace] = await createSessions(otherWorkspace, 1);

        const page = await engine().list({ workspace });
        expect(idsOf(page.items)).toEqual([inWorkspace!.id]);
        expect(page.items[0]!.workspace).toBe(workspace);

        const everything = await allSessionIds(engine());
        expect(everything).toContain(inWorkspace!.id);
        expect(everything).toContain(inOtherWorkspace!.id);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "archive sets and clears the flag, seen by getSession and the archived filter",
      async () => {
        if (!harnessCapabilities().has("archive")) return;
        const workspace = await subject.workspace();
        const [archived, kept] = await createSessions(workspace, 2);

        await engine().archive(archived!.id, true);
        expect((await engine().getSession(archived!.id)).archived).toBe(true);
        expect(idsOf((await engine().list({ workspace, archived: true })).items)).toEqual([archived!.id]);
        expect(idsOf((await engine().list({ workspace, archived: false })).items)).toEqual([kept!.id]);

        await engine().archive(archived!.id, false);
        expect((await engine().getSession(archived!.id)).archived).toBe(false);
        expect((await engine().list({ workspace, archived: true })).items).toEqual([]);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "pin sets and clears the flag, seen by getSession and the pinned filter",
      async () => {
        if (!harnessCapabilities().has("pin")) return;
        const workspace = await subject.workspace();
        const [pinned, unpinned] = await createSessions(workspace, 2);

        await engine().pin(pinned!.id, true);
        expect((await engine().getSession(pinned!.id)).pinned).toBe(true);
        expect(idsOf((await engine().list({ workspace, pinned: true })).items)).toEqual([pinned!.id]);
        expect(idsOf((await engine().list({ workspace, pinned: false })).items)).toEqual([unpinned!.id]);

        await engine().pin(pinned!.id, false);
        expect((await engine().getSession(pinned!.id)).pinned).toBe(false);
        expect((await engine().list({ workspace, pinned: true })).items).toEqual([]);
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "a session created or forked hidden is hidden from its first event on, until set listed",
      async () => {
        if (!harnessCapabilities().has("visibility")) return;
        const workspace = await subject.workspace();
        const [listed] = await createSessions(workspace, 1);
        expect(listed!.visibility).toBe("listed");
        const hidden = await engine().createSession({
          agent: EMPTY_AGENT,
          harness: subject.harness,
          model: subject.model,
          workspace,
          visibility: "hidden",
        });
        expect(hidden.visibility).toBe("hidden");
        expect(await engine().getSession(hidden.id)).toEqual(hidden);
        const events = engine().events({ session: hidden.id }, undefined)[Symbol.asyncIterator]();

        expect(idsOf((await engine().list({ workspace, visibility: "listed" })).items)).toEqual([listed!.id]);
        expect(idsOf((await engine().list({ workspace, visibility: "hidden" })).items)).toEqual([hidden.id]);
        expect(idsOf((await engine().list({ workspace })).items).sort()).toEqual([listed!.id, hidden.id].sort());

        if (harnessCapabilities().has("fork")) {
          expect((await engine().fork(hidden.id)).visibility).toBe("listed");
          expect((await engine().fork(listed!.id, undefined, { visibility: "hidden" })).visibility).toBe("hidden");
        }

        await engine().setVisibility(hidden.id, "listed");
        expect((await events.next()).value).toMatchObject({ type: "session.updated", summary: { visibility: "listed" } });
        await events.return?.();
        expect(await engine().getSession(hidden.id)).toEqual({ ...hidden, visibility: "listed" });
      },
      TEST_TIMEOUT_MS,
    );

    test(
      "rename sets the title, seen by getSession and list, and a blank name rejects invalid_input",
      async () => {
        if (!harnessCapabilities().has("rename")) return;
        const workspace = await subject.workspace();
        const [session] = await createSessions(workspace, 1);

        await engine().rename(session!.id, "  A chosen\nname ");
        expect(await engine().getSession(session!.id)).toMatchObject({ title: "A chosen name", updatedAt: session!.updatedAt });
        expect((await engine().list({ workspace })).items).toMatchObject([{ title: "A chosen name" }]);

        await expect(engine().rename(session!.id, " \n ")).rejects.toMatchObject({ code: "invalid_input" });
        expect((await engine().getSession(session!.id)).title).toBe("A chosen name");
      },
      TEST_TIMEOUT_MS,
    );

    test("archive, pin, setVisibility and rename of an unknown session reject not_found", async () => {
      // Each operation starts only when awaited: a rejection never waits unhandled behind the other one.
      const operations = [
        harnessCapabilities().has("archive") && (() => engine().archive(UNKNOWN_SESSION, true)),
        harnessCapabilities().has("pin") && (() => engine().pin(UNKNOWN_SESSION, true)),
        harnessCapabilities().has("visibility") && (() => engine().setVisibility(UNKNOWN_SESSION, "hidden")),
        harnessCapabilities().has("rename") && (() => engine().rename(UNKNOWN_SESSION, "A name")),
      ].filter((operation) => operation !== false);
      for (const operation of operations) {
        const error = await operation().then(
          () => undefined,
          (rejection: unknown) => rejection,
        );
        expect(error).toBeInstanceOf(EngineError);
        expect(error).toMatchObject({ code: "not_found" });
      }
    });

    test(
      "search finds a session by a word of its turn's text",
      async () => {
        if (!harnessCapabilities().has("search")) return;
        const workspace = await subject.workspace();
        const [session] = await createSessions(workspace, 1);
        const word = uniqueWord();
        const turn = await engine().send(session!.id, { message: [{ type: "text", text: `Remember ${word} please.` }] });
        expect((await engine().awaitTurn(turn)).status).toBe("completed");

        const matches = await engine().search(word, { workspace });
        expect(matches.length).toBeGreaterThan(0);
        for (const match of matches) {
          expect(match.session).toBe(session!.id);
          expect(match.snippet.length).toBeGreaterThan(0);
        }
      },
      TEST_TIMEOUT_MS,
    );
  });
}

function idsOf(sessions: SessionSummary[]): SessionId[] {
  return sessions.map((session) => session.id);
}

/** Every page of the workspace's list at one session per page. */
async function allPages(
  engine: Engine,
  workspace: string,
): Promise<{ items: SessionSummary[]; pageSizes: number[] }> {
  const items: SessionSummary[] = [];
  const pageSizes: number[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ workspace, limit: 1, cursor });
    items.push(...page.items);
    pageSizes.push(page.items.length);
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);
  return { items, pageSizes };
}

async function allSessionIds(engine: Engine): Promise<SessionId[]> {
  const ids: SessionId[] = [];
  let cursor: Cursor | undefined;
  do {
    const page = await engine.list({ cursor });
    ids.push(...idsOf(page.items));
    cursor = page.nextCursor ?? undefined;
  } while (cursor !== undefined);
  return ids;
}

/** A word of letters only, unlikely to occur in any other session. */
function uniqueWord(): string {
  const letters = crypto.randomUUID().replace(/[^a-f]/g, "");
  return `quokka${letters}`;
}
