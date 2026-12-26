// The app's routes to the zettelkasten (`store.ts`), behind the full token by `server.ts`.
// - `GET /zettelkasten/notes?query=` -> the notes, all of them without a query; `GET /zettelkasten/note?name=` -> one with its text
// - `POST /zettelkasten/read {name}` marks it as read, `POST /zettelkasten/delete {name}` deletes it, both -> `{ok: true}`
// - `POST /zettelkasten/edit {name, source, replaced}` replaces its whole file, `replaced` being the `source` it was read with
// - `POST /zettelkasten/move {name, folder}` moves it, "" for unsorted
// - `GET /zettelkasten/folders` -> their names; `POST /zettelkasten/folders/create {folder}`, `/rename {folder, to}`, `/delete {folder}`
// - A `ZettelkastenError` answers `{code, message}`; any other error propagates (500)
import { asRecord } from "../json.ts";
import {
  createFolder, deleteFolder, deleteNote, editNote, listFolders, listNotes, markRead, moveNote, readNote, renameFolder, searchNotes, ZettelkastenError,
} from "./store.ts";

const ERROR_STATUS: Record<ZettelkastenError["code"], number> = { not_found: 404, conflict: 409, invalid: 400 };

type Route = { method: "GET" | "POST"; answer: (request: Request, url: URL) => Promise<unknown> };

const ROUTES: Record<string, Route> = {
  "/zettelkasten/notes": { method: "GET", answer: (_request, url) => notesFor(url.searchParams.get("query")?.trim() ?? "") },
  "/zettelkasten/note": { method: "GET", answer: (_request, url) => readNote(url.searchParams.get("name") ?? "") },
  "/zettelkasten/read": { method: "POST", answer: (request) => changed(request, ({ name }) => markRead(name)) },
  "/zettelkasten/delete": { method: "POST", answer: (request) => changed(request, ({ name }) => deleteNote(name)) },
  "/zettelkasten/edit": { method: "POST", answer: (request) => changed(request, ({ name, source, replaced }) => editNote(name, source, replaced)) },
  "/zettelkasten/move": { method: "POST", answer: (request) => changed(request, ({ name, folder }) => moveNote(name, folder)) },
  "/zettelkasten/folders": { method: "GET", answer: listFolders },
  "/zettelkasten/folders/create": { method: "POST", answer: (request) => changed(request, ({ folder }) => createFolder(folder)) },
  "/zettelkasten/folders/rename": { method: "POST", answer: (request) => changed(request, ({ folder, to }) => renameFolder(folder, to)) },
  "/zettelkasten/folders/delete": { method: "POST", answer: (request) => changed(request, ({ folder }) => deleteFolder(folder)) },
};

const notesFor = (query: string) => (query ? searchNotes(query) : listNotes());

type Change = { name: string; folder: string; to: string; source: string; replaced: string };

async function changed(request: Request, change: (fields: Change) => Promise<void>): Promise<unknown> {
  const body = asRecord(await request.json().catch(() => undefined));
  const textOf = (value: unknown) => (typeof value === "string" ? value : "");
  const nameOf = (value: unknown) => textOf(value).trim();
  await change({ name: textOf(body.name), folder: nameOf(body.folder), to: nameOf(body.to), source: textOf(body.source), replaced: textOf(body.replaced) });
  return { ok: true };
}

/** The answer to a `/zettelkasten/*` request, `undefined` for any other path. */
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined> {
  const route = ROUTES[url.pathname];
  if (!route) return undefined;
  if (request.method !== route.method) return Response.json({ error: "method_not_allowed" }, { status: 405 });
  try {
    return Response.json(await route.answer(request, url));
  } catch (error) {
    if (!(error instanceof ZettelkastenError)) throw error;
    return Response.json({ code: error.code, message: error.message }, { status: ERROR_STATUS[error.code] });
  }
}
