/**
 * The Memory window's routes (contract user-memory-wiring, "genai-host Memory routes"): a thin translation of HTTP to
 * memory-store's `user_memory` plugin (contract user-memory-plugin), which owns every memory rule and shape.
 *
 * - `GET /memory/tree?path=` -> `topicTree`, `GET /memory/topic?path=` -> `readTopic`,
 *   `POST /memory/edit {edits}` -> `{results}` of `editTopics` with actor `user`
 * - A `UserMemoryError` answers `{code, message}` with the contract's status; any other error propagates (500)
 * - Production passes no root (the library default); tests pass their own temp root through `options`
 * - Served behind the full token by `server.ts`
 */
import {
  editTopics,
  readTopic,
  topicTree,
  UserMemoryError,
  type TopicEdit,
  type UserMemoryErrorCode,
  type UserMemoryOptions,
} from "memory-store/user-memory";
import type { Answer } from "../answer-schemas.ts";
import { asRecord } from "../json.ts";

/** Who a Memory window edit is recorded as. */
const WINDOW_ACTOR = "user";

const ERROR_STATUS: Record<UserMemoryErrorCode, number> = {
  invalid: 400,
  not_found: 404,
  exists: 409,
  conflict: 409,
  busy: 409,
  aborted: 409,
  corrupt: 500,
};

type Route = { method: "GET" | "POST"; answer: (request: Request, url: URL, options: UserMemoryOptions) => Promise<unknown> };

const ROUTES: Record<string, Route> = {
  "/memory/tree": { method: "GET", answer: treeFor },
  "/memory/topic": { method: "GET", answer: topicFor },
  "/memory/edit": { method: "POST", answer: editFromBody },
};

function treeFor(_request: Request, url: URL, options: UserMemoryOptions): Promise<Answer<"TopicNode">[]> {
  return topicTree(url.searchParams.get("path") ?? undefined, options);
}

function topicFor(_request: Request, url: URL, options: UserMemoryOptions): Promise<Answer<"Topic">> {
  return readTopic(url.searchParams.get("path") ?? "", options);
}

async function editFromBody(request: Request, _url: URL, options: UserMemoryOptions): Promise<unknown> {
  const body = await request.json().catch(() => {
    throw new UserMemoryError("invalid", 'the body must be JSON: {"edits": [...]}');
  });
  // The plugin validates the edits itself; this route only passes them on.
  const edits = asRecord(body).edits as TopicEdit[];
  const results = await editTopics(edits, { ...options, actor: WINDOW_ACTOR });
  return { results } satisfies Answer<"EditResults">;
}

/** The answer to a `/memory/*` request, `undefined` for any other path. */
export async function handleMemory(request: Request, url: URL, options: UserMemoryOptions = {}): Promise<Response | undefined> {
  const route = ROUTES[url.pathname];
  if (!route) return undefined;
  if (request.method !== route.method) return Response.json({ error: "method_not_allowed" }, { status: 405 });
  try {
    return Response.json(await route.answer(request, url, options));
  } catch (error) {
    if (!(error instanceof UserMemoryError)) throw error;
    return Response.json({ code: error.code, message: error.message }, { status: ERROR_STATUS[error.code] });
  }
}
