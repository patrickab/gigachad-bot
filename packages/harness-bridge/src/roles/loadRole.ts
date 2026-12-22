// `loadRole`: reads a `<name>.role.md` file into a `Role` (contract `role-files`, section "Format"; `include` and
// `hide` of contract `places`).
// The file and its `include` chain are read by `readRoleChain` (`../places/layerFile`), the one home of the field
// readers role files and place files share; every problem of one file lands in one `RoleError` as before.
// A role with `include` answers the chain merged by `flattenLayers` (`../places/merge`, the one merge of the package):
// base items first, nearest defaults, body and handoff, its own `name` and `path`, and in `hide` what the chain hides
// of lower places. A role without `include` skips the merge and loads exactly as it always did.
import { readRoleChain, roleFromChain } from "../places/layerFile";
import { flattenLayers } from "../places/merge";
import type { Role } from "./role";

export async function loadRole<H = unknown>(path: string): Promise<Role<H>> {
  const chain = await readRoleChain(path);
  const hasInclude = chain.layers.length > 1;
  const roleLayer = hasInclude ? flattenLayers(chain.layers) : chain.layers[0]!;
  return roleFromChain<H>(chain, roleLayer);
}
