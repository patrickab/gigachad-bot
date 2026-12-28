/**
 * The app's Findings panel over HTTP, from memory-store's `exploration` plugin, which owns the store and the order of the
 * panel.
 * - `GET /explorations/panel?repository=<name>&directory=<checkout>` -> `FindingsPanel`; `session` and `open` repeatable,
 *   `exploration=<path>` picks the one shown
 * - `session=<id>` narrows to the findings these agent sessions or chats recorded or saw again, and to those whose plan
 *   came from such a chat
 * - `POST /explorations/details` `{directory, findings: [{exploration, id}]}` -> `{findings: [FindingDetails]}`
 * - `POST /explorations/dismiss` `{findings, reason}` -> `{}`, recorded as the user's
 * - `POST /explorations/reopen` `{findings}` -> `{}`, log after log; an open finding is refused with 409
 * - `POST /explorations/clean-up` `{repository, directory}` -> `{}` once the factory took it, which runs it (`explainers.ts`);
 *   409 while one is not finished and in a preview, 503 when the factory cannot be started
 * - The request's shape is checked here; the refusals of library and factory pass as `{code, message}`
 * - Served behind the full token by `server.ts`
 */
import {
  dismissFindings, readFindingDetails, readFindingsPanel, reopenFindings,
  type FindingRef, type PanelSection,
} from "memory-store/exploration";
import type { Answer } from "./answer-schemas.ts";
import { startCleanUp } from "./explainers.ts";

type Options = { root?: string };

type Route = { method: "GET" | "POST"; answer: (request: Request, url: URL, options: Options) => Promise<unknown> };

const PANEL_SECTIONS: readonly string[] = ["medium", "closedByExplainer"] satisfies PanelSection[];
/** Who the app's dismissals and reopenings are recorded as. */
const APP_USER = "user";

/** A request of the wrong shape, answered like the library's `invalid`. */
class InvalidRequest extends Error {
  readonly code = "invalid";
}

/** The `session` parameters, undefined without one: no narrowing. */
function sessionsOf(url: URL): string[] | undefined {
  const sessions = url.searchParams.getAll("session");
  return sessions.length === 0 ? undefined : sessions;
}

function requiredParameter(url: URL, name: string): string {
  const value = url.searchParams.get(name);
  if (!value) throw new InvalidRequest(`the parameter ${name} is required`);
  return value;
}

function openSectionsOf(url: URL): PanelSection[] {
  const sections = url.searchParams.getAll("open");
  if (!sections.every((section) => PANEL_SECTIONS.includes(section))) {
    throw new InvalidRequest(`open takes ${PANEL_SECTIONS.join(" or ")}, got ${sections.join(", ")}`);
  }
  return sections as PanelSection[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

async function readBody(request: Request): Promise<Record<string, unknown>> {
  const body: unknown = await request.json().catch(() => undefined);
  if (!isRecord(body)) throw new InvalidRequest("the body must be a JSON object");
  return body;
}

function textField(body: Record<string, unknown>, name: string): string {
  const value = body[name];
  if (typeof value !== "string") throw new InvalidRequest(`${name} must be a string`);
  return value;
}

function findingRefs(body: Record<string, unknown>): FindingRef[] {
  const isFindingRef = (ref: unknown): boolean => isRecord(ref) && typeof ref.exploration === "string" && typeof ref.id === "string";
  const { findings } = body;
  if (!Array.isArray(findings) || !findings.every(isFindingRef)) throw new InvalidRequest("findings must be an array of {exploration, id}");
  return findings as FindingRef[];
}

const ROUTES: Record<string, Route> = {
  "/explorations/panel": {
    method: "GET",
    answer: (_request, url, options): Promise<Answer<"FindingsPanel">> => {
      const panelRequest = {
        directory: requiredParameter(url, "directory"),
        sessions: sessionsOf(url),
        exploration: url.searchParams.get("exploration") ?? undefined,
        open: openSectionsOf(url),
      };
      return readFindingsPanel(requiredParameter(url, "repository"), panelRequest, options);
    },
  },
  "/explorations/details": {
    method: "POST",
    answer: async (request, _url, options) => {
      const body = await readBody(request);
      const findings = await readFindingDetails(findingRefs(body), textField(body, "directory"), options);
      return { findings } satisfies Answer<"FindingDetailsList">;
    },
  },
  "/explorations/dismiss": {
    method: "POST",
    answer: async (request, _url, options) => {
      const body = await readBody(request);
      await dismissFindings(findingRefs(body), textField(body, "reason"), APP_USER, options);
      return {} satisfies Answer<"Acknowledged">;
    },
  },
  "/explorations/reopen": {
    method: "POST",
    answer: async (request, _url, options) => {
      const refs = findingRefs(await readBody(request));
      for (const [exploration, refsOfLog] of Map.groupBy(refs, (ref) => ref.exploration)) {
        await reopenFindings(exploration, refsOfLog.map((ref) => ref.id), APP_USER, options);
      }
      return {} satisfies Answer<"Acknowledged">;
    },
  },
  "/explorations/clean-up": {
    method: "POST",
    answer: async (request) => {
      await startCleanUp(textField(await readBody(request), "directory"));
      return {} satisfies Answer<"Acknowledged">;
    },
  },
};

const ERROR_STATUS: Record<string, number> = { invalid: 400, invalid_path: 400, not_found: 404, refused: 409, unavailable: 503 };

/** The answer to an `/explorations` request, `undefined` for any other path. */
export async function handleExplorations(request: Request, url: URL, options: Options = {}): Promise<Response | undefined> {
  const route = ROUTES[url.pathname];
  if (!route) return undefined;
  if (request.method !== route.method) return Response.json({ error: "method_not_allowed" }, { status: 405 });
  try {
    return Response.json(await route.answer(request, url, options));
  } catch (error) {
    const { code, message } = error as { code?: string; message: string };
    const status = code === undefined ? undefined : ERROR_STATUS[code];
    if (status === undefined) throw error;
    return Response.json({ code, message }, { status });
  }
}
