// What connectors add to agents and to the sign-in flow (contracts `connectors`, `wave-agent-library-specification-237`):
// the layer kind `connectors`, which gives an agent the MCP servers it names, and the login kind `connector`.
// - Of several sources the first that has a name wins, for the layer and for the login alike
// - A login is that of a connector's current version; an older version with the same connection uses it too
// - A browser connector without a login is asked once whether it needs one, since outside bundles often give only an
//   address. The answers live as long as the kinds: make them once per process
// - Nothing here names a harness: it keeps the logins behind `ConnectorLogins`
// Works with `connector.ts` (the definition), `serverSignIn.ts` (the question to a server) and `agents/layerKinds.ts`
// (the kind `tools`, which limits a connector's tools without knowing this one).
import { setTimeout as delay } from "node:timers/promises";
import type { AgentIssue, LayerKind, LayerRef } from "../agents/types";
import type { Json, McpServer } from "../contract";
import { loginId, SignInRefused, type Login, type LoginId, type LoginKind } from "../logins/logins";
import { isFilledString, isPlainObject } from "../values";
import { isSameConnectorName, sameConnection, type Connector, type ConnectorSource } from "./connector";
import type { ConnectorLogins } from "./connectorLogins";
import { needsSignIn } from "./serverSignIn";

const LAYER = "connectors";
const LOGIN = "connector";
const LONGEST_WAIT_MS = 2_000;
const RETRY_AFTER_MS = 60_000;

/** `open`: nothing is stored and the server needs no login. */
type LoginState = Login["state"] | "open";
type ServerOrIssue = { server: McpServer } | { issue: AgentIssue };
/** `isOpen` is false until the server has said otherwise. */
type ServerQuestion = { isOpen: boolean; askAgainAt: number; answeredOrWaited: Promise<void> };

/** Both kinds of one call share what they learned about servers that need no login. */
export function connectorKinds(options: { sources: readonly ConnectorSource[]; logins: ConnectorLogins }): {
  layerKind: LayerKind;
  loginKind: LoginKind;
} {
  const { sources, logins } = options;
  const isOpenServer = openServerMemory();

  async function loginState(connector: Connector): Promise<LoginState> {
    const state = await logins.state(connector);
    const isOpen = state === "signed_out" && (await isOpenServer(connector));
    return isOpen ? "open" : state;
  }

  async function serverOrIssue(ref: LayerRef): Promise<ServerOrIssue> {
    const connector = await findConnector(ref, sources);
    if (connector === null) {
      const text = `The connector "${ref.name}" is not available, so the agent runs without it.`;
      return { issue: { kind: "missing", layer: LAYER, name: ref.name, text } };
    }
    if (connector.signIn.type === "none") return { server: mcpServerOf(connector) };

    const state = await loginState(connector);
    if (state === "signed_in" || state === "open") return { server: mcpServerOf(connector) };
    const current = await findConnector({ name: connector.name }, sources);
    return { issue: signInIssue(connector, state, current) };
  }

  /** The current connector of that name when it has a login. */
  async function connectorWithLogin(name: string): Promise<Connector | null> {
    const connector = await findConnector({ name }, sources);
    return connector !== null && hasLogin(connector) ? connector : null;
  }

  const layerKind: LayerKind<LayerRef[]> = {
    kind: LAYER,
    parse: parseConnectorRefs,
    async apply(refs) {
      const results = await Promise.all(refs.map(serverOrIssue));
      const mcpServers = results.flatMap((result) => ("server" in result ? [result.server] : []));
      const issues = results.flatMap((result) => ("issue" in result ? [result.issue] : []));
      return { layer: { mcpServers }, issues };
    },
  };

  const loginKind: LoginKind = {
    kind: LOGIN,
    async list() {
      const connectors = (await currentConnectors(sources)).filter(hasLogin);
      return Promise.all(connectors.map(async (connector) => loginOf(connector, await loginState(connector))));
    },
    async signIn(name, _method, interaction) {
      const connector = await connectorWithLogin(name);
      if (connector === null) throw new SignInRefused(`There is no connector "${name}" to sign in to`);
      await logins.signIn(connector, interaction);
    },
    async signOut(name) {
      const connector = await connectorWithLogin(name);
      if (connector !== null) await logins.signOut(connector);
    },
  };

  return { layerKind, loginKind };
}

function parseConnectorRefs(value: Json, problems: string[]): LayerRef[] {
  const isRefList = Array.isArray(value) && value.every(isConnectorRef);
  if (!isRefList) {
    problems.push(`${LAYER}: must be a list of connector names`);
    return [];
  }
  const refs = value as LayerRef[];
  refs.forEach(({ name }, index) => {
    const earlier = refs.slice(0, index).find((ref) => isSameConnectorName(ref.name, name));
    if (earlier !== undefined) problems.push(`${LAYER}: "${earlier.name}" and "${name}" are the same connector, name it once`);
  });
  return refs;
}

function isConnectorRef(value: Json): boolean {
  if (!isPlainObject(value)) return false;
  return isFilledString(value.name) && (value.version === undefined || isFilledString(value.version));
}

async function findConnector(ref: LayerRef, sources: readonly ConnectorSource[]): Promise<Connector | null> {
  for (const source of sources) {
    const connector = await source.findConnector(ref);
    if (connector !== null) return connector;
  }
  return null;
}

/** The current connectors of all sources, each name once. */
async function currentConnectors(sources: readonly ConnectorSource[]): Promise<Connector[]> {
  const connectors = (await Promise.all(sources.map((source) => source.listConnectors()))).flat();
  const firstOfName = (name: string) => connectors.find((connector) => isSameConnectorName(connector.name, name));
  return connectors.filter((connector) => firstOfName(connector.name) === connector);
}

function hasLogin({ signIn }: Connector): boolean {
  return signIn.type !== "none";
}

function mcpServerOf({ name, description, connection, signIn }: Connector): McpServer {
  const { type: _type, ...connectionFields } = connection;
  return {
    name,
    ...connectionFields,
    isOnDemand: true,
    ...(description !== "" && { description }),
    ...(signIn.type !== "none" && { signIn }),
  };
}

/** `current`: the connector the owner can sign in to, null when the name has none any more. */
function signInIssue(connector: Connector, state: "signed_out" | "expired", current: Connector | null): AgentIssue {
  const { label } = connector;
  const login = connectorLoginId(current ?? connector);
  const helpsToSignIn = current !== null && hasLogin(current) && sameConnection(current, connector);
  if (!helpsToSignIn) {
    const text = `The agent was made for an earlier version of ${label} that cannot be signed in to any more, so it runs without it.`;
    return { kind: "sign_in", login, text };
  }
  const text =
    state === "expired"
      ? `The login of ${label} has expired, so the agent runs without it until you sign in again.`
      : `You are not signed in to ${label}, so the agent runs without it until you do.`;
  return { kind: "sign_in", login, text };
}

function loginOf(connector: Connector, state: LoginState): Login {
  const isOpen = state === "open";
  const isKey = connector.signIn.type === "key";
  return {
    id: connectorLoginId(connector),
    label: connector.label,
    state: isOpen ? "signed_in" : state,
    methods: [isKey ? { method: "key", label: "Enter a key" } : { method: "browser", label: "Sign in with the browser" }],
    canSignOut: state === "signed_in" || state === "expired",
    note: isOpen ? `${connector.label} works without a login.` : null,
  };
}

function connectorLoginId({ name }: Connector): LoginId {
  return loginId(LOGIN, name);
}

/** Says whether a browser connector's server needs no login. All callers share one question and its answer. */
function openServerMemory(): (connector: Connector) => Promise<boolean> {
  const questions = new Map<string, ServerQuestion>();

  return async function isOpenServer({ connection, signIn }) {
    if (connection.type !== "http" || signIn.type !== "browser") return false;
    const server = JSON.stringify([connection.url, connection.headers ?? {}]);
    let question = questions.get(server);
    if (question === undefined || Date.now() >= question.askAgainAt) {
      question = askServer(connection);
      questions.set(server, question);
    }
    await question.answeredOrWaited;
    return question.isOpen;
  };
}

/** An answer later than the longest wait still counts for whoever asks then. */
function askServer(server: { url: string; headers?: Record<string, string> }): ServerQuestion {
  const answered = needsSignIn(server).then(
    (isLoginNeeded) => {
      question.isOpen = !isLoginNeeded;
    },
    () => {
      question.askAgainAt = Date.now() + RETRY_AFTER_MS;
    },
  );
  const answeredOrWaited = Promise.race([answered, delay(LONGEST_WAIT_MS, undefined, { ref: false })]);
  const question: ServerQuestion = { isOpen: false, askAgainAt: Infinity, answeredOrWaited };
  return question;
}
