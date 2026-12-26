/**
 * Connectors as genai-host wires them: one `connectorKinds` over a library and Pi's connector logins, its layer kind in the
 * engine bridge (`index.ts`) and its login kind in the sign-in routes (`../logins.ts`), over a fake engine. Library,
 * agent files and Pi agent dir are temporary folders.
 */
import { afterEach, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { connectorKinds, openLibrary, type AgentDefinition, type Connector, type Engine, type SessionId } from "harness-bridge";
import { piConnectorLogins } from "harness-bridge/pi";
import type { RunningToolServer } from "harness-bridge/tools";
import { createLogins, type SignInFlow } from "../logins.ts";
import { createEngineBridge } from "./index.ts";

const LOGIN = "connector:tracker";
const KEY = "secret-key-of-the-owner";
const THREAD = "session-1" as SessionId;
const TRACKER = {
  name: "tracker",
  label: "Tracker",
  description: "Lists and files issues",
  connection: { type: "http", url: "http://127.0.0.1:9/mcp" },
  signIn: { type: "key", header: "Authorization", prefix: "Bearer " },
} satisfies Connector;

const temporaryFolders: string[] = [];

afterEach(() => {
  for (const folder of temporaryFolders.splice(0)) rmSync(folder, { recursive: true, force: true });
});

function temporaryFolder(): string {
  const folder = mkdtempSync(join(tmpdir(), "engine-connectors-"));
  temporaryFolders.push(folder);
  return folder;
}

/** genai-host's wiring of connectors, with a thread of an agent naming the library's `tracker`. */
async function startWithAgentNamingTracker() {
  const library = openLibrary({ directory: temporaryFolder() });
  const origin = { catalogue: "address", entry: "tracker", version: "1", label: "127.0.0.1", url: null };
  await library.install({ kind: "connector", connector: TRACKER }, origin);
  const agentsDirectory = temporaryFolder();
  writeFileSync(join(agentsDirectory, "triage.md"), "---\nname: Triage\ndescription: Sorts issues\nconnectors: [tracker]\n---\nSort.");
  const rolesDirectory = temporaryFolder();
  writeFileSync(join(rolesDirectory, "coding.role.md"), "---\nname: coding\ndefaults:\n  harness: pi-bare\n  model: m\n---\nYou code.");

  const definitions: AgentDefinition[] = [];
  const engine = {
    createSession: async ({ agent }: { agent: AgentDefinition }) => {
      definitions.push(agent);
      return { id: THREAD };
    },
    getSession: async () => ({ id: THREAD, workspace: rolesDirectory, harness: "pi-bare", model: "m", thinking: null, status: "idle" }),
    setAgent: async (_session: SessionId, agent: AgentDefinition) => void definitions.push(agent),
    setModel: async () => undefined,
    send: async () => "turn-1",
  } as unknown as Engine;

  const connectors = connectorKinds({ sources: [library], logins: piConnectorLogins({ agentDir: temporaryFolder() }) });
  const bridge = createEngineBridge({
    connect: async () => engine,
    rolesDirectory,
    globalPlaceFile: null,
    agentsDirectory,
    installed: library,
    connectorLayer: connectors.layerKind,
  });
  const toolServer = { notice: () => undefined, latestGrant: () => undefined } as unknown as RunningToolServer;
  const record = { role: "coding", deviations: {}, agent: { id: "own:triage", version: null, name: "Triage" } };
  bridge.serveTools(toolServer, {
    records: { threadConfig: async () => record, createThreadConfig: async () => true, hasPlugins: async () => false },
  });
  const logins = createLogins([connectors.loginKind]);

  async function answer<Body>(handle: typeof bridge.handle, path: string, body?: object): Promise<Body> {
    const url = new URL(`http://genai-host${path}`);
    const init = body && { method: "POST", body: JSON.stringify(body) };
    const response = (await handle(new Request(url, init), url))!;
    expect(response.ok).toBe(true);
    return (response.status === 204 ? undefined : await response.json()) as Body;
  }

  const engineCall = (method: string, ...args: unknown[]) => answer(bridge.handle, "/engine/call", { method, args });

  async function agentIssues(): Promise<object[]> {
    const [agent] = await answer<{ issues: object[] }[]>(bridge.handle, "/engine/agents");
    return agent!.issues;
  }

  async function signIn(): Promise<void> {
    let flow = await answer<SignInFlow>(logins.handle, "/logins/sign-in", { login: LOGIN, method: "key" });
    while (flow.state === "running") {
      const { id, question } = flow;
      flow = question
        ? await answer<SignInFlow>(logins.handle, `/logins/sign-in/${id}/answer`, { question: question.id, value: KEY })
        : await answer<SignInFlow>(logins.handle, `/logins/sign-in/${id}`);
      await Bun.sleep(5);
    }
    expect(flow.state).toBe("done");
  }

  return {
    definitions,
    agentIssues,
    signIn,
    signOut: () => answer(logins.handle, "/logins/sign-out", { login: LOGIN }),
    startThread: () => engineCall("createSession", { role: "coding", agent: { id: "own:triage" }, workspace: rolesDirectory }),
    nextTurn: () => engineCall("send", THREAD, { message: [] }),
  };
}

test("a connector an agent names asks for a sign-in, reaches the thread after it and is withheld after a sign-out", async () => {
  const { definitions, agentIssues, signIn, signOut, startThread, nextTurn } = await startWithAgentNamingTracker();
  const signInIssue = expect.objectContaining({ kind: "sign_in", login: LOGIN });

  expect(await agentIssues()).toEqual([signInIssue]);
  await startThread();
  expect(definitions.at(-1)!.mcpServers).toEqual([]);

  await signIn();
  expect(await agentIssues()).toEqual([]);
  await nextTurn();
  expect(definitions.at(-1)!.mcpServers).toEqual([
    {
      name: "tracker",
      url: "http://127.0.0.1:9/mcp",
      isOnDemand: true,
      description: "Lists and files issues",
      signIn: TRACKER.signIn,
    },
  ]);
  expect(JSON.stringify(definitions.at(-1))).not.toContain(KEY);

  await signOut();
  expect(await agentIssues()).toEqual([signInIssue]);
  await nextTurn();
  expect(definitions.at(-1)!.mcpServers).toEqual([]);
});
