/**
 * The one sign-in flow for everything that needs a login (contracts sign-in, genai-host-routes). It knows no service:
 * each login kind (`LoginKind` of harness-bridge) lists its logins and signs in and out.
 *
 * - `GET /logins?kind=` -> `Login[]`; `POST /logins/sign-in` `{login, method}` -> `SignInFlow`;
 *   `GET` and `DELETE /logins/sign-in/{flow}`; `POST /logins/sign-in/{flow}/answer` `{question, value}` -> `SignInFlow`;
 *   `POST /logins/sign-out` `{login}`. An error answers `{error}`
 * - Served behind the full token by `server.ts`; `/logins/renew` is not of this module
 *
 * State: the flows, in memory only. An ended one is forgotten after `ENDED_FLOW_KEPT_MS`, one nobody completes ends
 * after `FLOW_LIMIT_MS`, so that it does not listen for a browser forever.
 *
 * Invariants:
 * - An answer goes to the kind that asked and is kept nowhere: no route, log or error holds one. Errors of a kind other
 *   than `SignInRefused` are therefore neither shown nor logged with their text
 * - One running flow per login: a new one starts its kind only after the older one has ended, so both never listen on
 *   the same port
 */
import { randomUUID } from "node:crypto";
import {
  SignInRefused,
  type Login,
  type LoginKind,
  type SignInInfo,
  type SignInInteraction,
  type SignInQuestion,
} from "harness-bridge";
import { asRecord } from "./json.ts";

const ENDED_FLOW_KEPT_MS = 10 * 60_000;
const FLOW_LIMIT_MS = 30 * 60_000;
const UNEXPECTED_FAILURE = "The sign-in failed. Start it again";

type SignInPage = Omit<Extract<SignInInfo, { type: "page" }>, "type">;
type SignInDeviceCode = Omit<Extract<SignInInfo, { type: "device_code" }>, "type">;

export type SignInFlow = {
  id: string;
  login: string;
  state: "running" | "done" | "failed" | "cancelled";
  question: (SignInQuestion & { id: string }) | null;
  page: SignInPage | null;
  deviceCode: SignInDeviceCode | null;
  progress: string | null;
  error: string | null;
};

type OpenQuestion = { id: string; question: SignInQuestion; answer: (value: string) => void };

class SignInCancelled extends Error {}

class RouteError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

/** One sign-in from its start to its end. */
class Flow {
  readonly id = randomUUID();
  /** Resolves when the kind has ended, however it did. */
  readonly ended: Promise<void>;
  state: SignInFlow["state"] = "running";
  private readonly abort = new AbortController();
  private openQuestions: OpenQuestion[] = [];
  private page: SignInPage | null = null;
  private deviceCode: SignInDeviceCode | null = null;
  private progress: string | null = null;
  private error: string | null = null;

  constructor(readonly login: string, signIn: (interaction: SignInInteraction) => Promise<void>) {
    this.ended = this.run(signIn);
  }

  /** Resolves once the kind has ended; a login it had already stored by then stays, and the flow is `done`. */
  cancel(): Promise<void> {
    this.abort.abort(new SignInCancelled());
    return this.ended;
  }

  answer(questionId: string, value: string): void {
    const open = this.openQuestions.find(({ id }) => id === questionId);
    if (!open) throw new RouteError(409, "This question is no longer open");
    this.close(open);
    open.answer(value);
  }

  view(): SignInFlow {
    const { id, login, state, page, deviceCode, progress, error } = this;
    const open = this.openQuestions[0];
    return { id, login, state, question: open ? { ...open.question, id: open.id } : null, page, deviceCode, progress, error };
  }

  private async run(signIn: (interaction: SignInInteraction) => Promise<void>): Promise<void> {
    const { signal } = this.abort;
    const limit = setTimeout(() => {
      this.abort.abort(new SignInRefused("The sign-in was not completed in time. Start it again"));
    }, FLOW_LIMIT_MS);
    try {
      await signIn({ signal, ask: (question, withdrawn) => this.ask(question, withdrawn), show: (info) => this.show(info) });
      this.state = "done";
    } catch (failure) {
      const cause: unknown = signal.aborted ? signal.reason : failure;
      this.state = cause instanceof SignInCancelled ? "cancelled" : "failed";
      if (this.state === "failed") this.error = cause instanceof SignInRefused ? cause.message : UNEXPECTED_FAILURE;
    } finally {
      clearTimeout(limit);
      this.openQuestions = [];
      this.page = this.deviceCode = this.progress = null;
    }
  }

  private async ask(question: SignInQuestion, withdrawn?: AbortSignal): Promise<string> {
    const { signal } = this.abort;
    const closing = withdrawn ? AbortSignal.any([signal, withdrawn]) : signal;
    closing.throwIfAborted();
    const { promise, resolve, reject } = Promise.withResolvers<string>();
    const open: OpenQuestion = { id: randomUUID(), question, answer: resolve };
    const withdraw = () => {
      this.close(open);
      reject(closing.reason);
    };
    this.openQuestions.push(open);
    closing.addEventListener("abort", withdraw, { once: true });
    try {
      return await promise;
    } finally {
      closing.removeEventListener("abort", withdraw);
    }
  }

  private close(question: OpenQuestion): void {
    this.openQuestions = this.openQuestions.filter((open) => open !== question);
  }

  private show(info: SignInInfo): void {
    if (this.state !== "running") return;
    if (info.type === "progress") {
      this.progress = info.message;
      return;
    }
    const { type, ...shown } = info;
    this.page = type === "page" ? (shown as SignInPage) : null;
    this.deviceCode = type === "device_code" ? (shown as SignInDeviceCode) : null;
  }
}

export type Logins = {
  /** The answer to a request for one of the paths above, undefined for any other path. */
  handle(request: Request, url: URL): Promise<Response | undefined>;
};

type Handler = (request: Request, url: URL, flowId: string) => Promise<Response>;

export function createLogins(kinds: LoginKind[]): Logins {
  const flows = new Map<string, Flow>();

  /** The login with its kind and its name there; 404 when no kind lists it. */
  async function findLogin(id: string): Promise<{ kind: LoginKind; name: string; login: Login }> {
    const kind = kinds.find((candidate) => id.startsWith(`${candidate.kind}:`));
    const login = (await kind?.list())?.find((candidate) => candidate.id === id);
    if (!kind || !login) throw new RouteError(404, "There is no such login");
    return { kind, name: id.slice(kind.kind.length + 1), login };
  }

  function findFlow(id: string): Flow {
    const flow = flows.get(id);
    if (!flow) throw new RouteError(404, "This sign-in is unknown or was forgotten. Start it again");
    return flow;
  }

  async function list(_request: Request, url: URL): Promise<Response> {
    const kindName = url.searchParams.get("kind");
    const asked = kindName === null ? kinds : kinds.filter(({ kind }) => kind === kindName);
    const logins = await Promise.all(asked.map((kind) => kind.list()));
    return Response.json(logins.flat());
  }

  async function startSignIn(request: Request): Promise<Response> {
    const body = await stringFields(request, ["login", "method"]);
    const { kind, name, login } = await findLogin(body.login);
    const method = login.methods.find((offered) => offered.method === body.method)?.method;
    if (!method) throw new RouteError(400, `${login.label} does not offer this way to sign in`);

    const older = [...flows.values()].filter((flow) => flow.login === login.id && flow.state === "running");
    const olderEnded = Promise.all(older.map((flow) => flow.cancel()));
    const flow = new Flow(login.id, async (interaction) => {
      await olderEnded;
      interaction.signal.throwIfAborted();
      await kind.signIn(name, method, interaction);
    });
    flows.set(flow.id, flow);
    void flow.ended.then(() => setTimeout(() => flows.delete(flow.id), ENDED_FLOW_KEPT_MS).unref());
    return Response.json(flow.view());
  }

  async function readFlow(_request: Request, _url: URL, flowId: string): Promise<Response> {
    return Response.json(findFlow(flowId).view());
  }

  async function cancelFlow(_request: Request, _url: URL, flowId: string): Promise<Response> {
    await findFlow(flowId).cancel();
    return new Response(null, { status: 204 });
  }

  async function answerQuestion(request: Request, _url: URL, flowId: string): Promise<Response> {
    const flow = findFlow(flowId);
    const { question, value } = await stringFields(request, ["question", "value"]);
    flow.answer(question, value);
    return Response.json(flow.view());
  }

  async function signOut(request: Request): Promise<Response> {
    const body = await stringFields(request, ["login"]);
    const { kind, name, login } = await findLogin(body.login);
    if (!login.canSignOut) throw new RouteError(409, `gigachad keeps no login of ${login.label} to sign out`);
    await kind.signOut(name);
    return new Response(null, { status: 204 });
  }

  const routes: { path: RegExp; handlers: Record<string, Handler> }[] = [
    { path: /^\/logins$/, handlers: { GET: list } },
    { path: /^\/logins\/sign-in$/, handlers: { POST: startSignIn } },
    { path: /^\/logins\/sign-in\/([^/]+)$/, handlers: { GET: readFlow, DELETE: cancelFlow } },
    { path: /^\/logins\/sign-in\/([^/]+)\/answer$/, handlers: { POST: answerQuestion } },
    { path: /^\/logins\/sign-out$/, handlers: { POST: signOut } },
  ];

  return {
    async handle(request, url) {
      const route = routes.find(({ path }) => path.test(url.pathname));
      if (!route) return undefined;
      const handler = route.handlers[request.method];
      if (!handler) return Response.json({ error: "method_not_allowed" }, { status: 405 });
      const flowId = route.path.exec(url.pathname)?.[1] ?? "";
      try {
        return await handler(request, url, flowId);
      } catch (error) {
        if (error instanceof RouteError) return Response.json({ error: error.message }, { status: error.status });
        // Only its name: the text of a kind's error can quote a file or a reply that holds a login
        console.warn(`genai-host: ${request.method} /logins failed: ${error instanceof Error ? error.name : typeof error}`);
        return Response.json({ error: "The logins could not be read or changed" }, { status: 500 });
      }
    },
  };
}

/** The named fields of a JSON body, each a string; 400 otherwise, without quoting the body. */
async function stringFields<Name extends string>(request: Request, names: Name[]): Promise<Record<Name, string>> {
  const body = asRecord(await request.json().catch(() => undefined));
  const areStrings = names.every((name) => typeof body[name] === "string");
  if (!areStrings) throw new RouteError(400, `The body must be JSON with the texts ${names.join(" and ")}`);
  return body as Record<Name, string>;
}
