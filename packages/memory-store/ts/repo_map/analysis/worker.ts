/** Entry of a parse worker: extracts each file it is sent. */
import { extract } from "./extract.ts";
import { unitFor } from "./languages/index.ts";
import { serveExtractions } from "./pool.ts";

serveExtractions(async (path, content) => {
  const unit = unitFor(path);
  if (unit === null) throw new Error(`${path} has no language unit; a parse worker extracts only files with a grammar`);
  return extract(content, unit);
});
