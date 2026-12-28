// The HTTP routes under `/zettelkasten/`, through which the app lists, searches, reads and changes notes, folders and images.
// A refusal of the store answers `{code, message}`, any other error is thrown.
import type { Answer } from "../answer-schemas.ts";
import { methodNotAllowed } from "../auth.ts";
import { asRecord } from "../json.ts";
import {
  createFolder, deleteFolder, deleteNote, editNote, listFolders, listNotes, markRead, moveNote, readImage, readNote, renameFolder, saveImage, searchNotes, ZettelkastenError,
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
  "/zettelkasten/images": { method: "POST", answer: (request) => fieldsOf(request).then(({ name, data }) => saveImage(name, data)) },
  "/zettelkasten/image": { method: "GET", answer: (_request, url) => readImage(url.searchParams.get("name") ?? "") },
  "/zettelkasten/folders": { method: "GET", answer: listFolders },
  "/zettelkasten/folders/create": { method: "POST", answer: (request) => changed(request, ({ folder }) => createFolder(folder)) },
  "/zettelkasten/folders/rename": { method: "POST", answer: (request) => changed(request, ({ folder, to }) => renameFolder(folder, to)) },
  "/zettelkasten/folders/delete": { method: "POST", answer: (request) => changed(request, ({ folder }) => deleteFolder(folder)) },
};

const notesFor = (query: string) => (query ? searchNotes(query) : listNotes());

type Fields = { name: string; folder: string; to: string; source: string; replaced: string; data: string };

async function changed(request: Request, change: (fields: Fields) => Promise<void>): Promise<unknown> {
  await change(await fieldsOf(request));
  return { ok: true } satisfies Answer<"ZettelkastenDone">;
}

async function fieldsOf(request: Request): Promise<Fields> {
  const body = asRecord(await request.json().catch(() => undefined));
  const textOf = (value: unknown) => (typeof value === "string" ? value : "");
  const nameOf = (value: unknown) => textOf(value).trim();
  return {
    name: textOf(body.name), folder: nameOf(body.folder), to: nameOf(body.to), source: textOf(body.source), replaced: textOf(body.replaced), data: textOf(body.data),
  };
}

/** The answer to a `/zettelkasten/*` request, `undefined` for any other path. */
export async function handleZettelkasten(request: Request, url: URL): Promise<Response | undefined> {
  const route = ROUTES[url.pathname];
  if (!route) return undefined;
  if (request.method !== route.method) return methodNotAllowed();
  try {
    return Response.json(await route.answer(request, url));
  } catch (error) {
    if (!(error instanceof ZettelkastenError)) throw error;
    return Response.json({ code: error.code, message: error.message }, { status: ERROR_STATUS[error.code] });
  }
}
