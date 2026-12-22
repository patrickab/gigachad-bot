/**
 * Test-only parse worker entry (ts/analysis/pool.test.ts): extracts like ../worker.ts, except for a path naming a
 * fault, which makes the extraction throw, the worker die, or a grammar be unavailable.
 */
import { RepoMapError } from "../../types.ts";
import { extract } from "../extract.ts";
import { unitFor } from "../languages/index.ts";
import { serveExtractions } from "../pool.ts";

const EXIT_CODE_OF_A_DYING_WORKER = 1;

serveExtractions(async (path, content) => {
  if (path.includes("extraction-throws")) throw new Error(`extraction of ${path} fails on purpose`);
  if (path.includes("worker-dies")) process.exit(EXIT_CODE_OF_A_DYING_WORKER);
  if (path.includes("grammar-missing")) throw new RepoMapError("grammar_unavailable", `the grammar of ${path} is missing on purpose`);
  return extract(content, unitFor(path)!);
});
