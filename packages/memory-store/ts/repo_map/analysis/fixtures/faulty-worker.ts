/**
 * Test-only parse worker that fails on purpose for paths naming a fault.
 *
 * Paths under `unparsed/` are answered without a parse, which spares compiling grammars.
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
  if (path.startsWith("unparsed/")) return { outcome: "ok", definitions: [], imports: [] };
  return extract(content, unitFor(path)!);
});
