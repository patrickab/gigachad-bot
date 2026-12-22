/**
 * Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found
 * by path as on the calling thread. Loaded from disk by Bun itself, relative to ./pool.ts, never through a bundler.
 */
import { extract } from "./extract.ts";
import { unitFor } from "./languages/index.ts";
import { serveExtractions } from "./pool.ts";

serveExtractions(async (path, content) => {
  const unit = unitFor(path);
  if (unit === null) throw new Error(`${path} has no language unit; a parse worker extracts only files with a grammar`);
  return extract(content, unit);
});
