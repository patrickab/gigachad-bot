// Loads a role file `<name>.role.md` together with the base roles it includes.
import type { PlaceLayer } from "../places/layer";
import { readRoleChain, type RoleChain } from "../places/layerFile";
import { flattenLayers } from "../places/merge";
import { RoleError, type Role } from "./role";

/** Rejects `RoleError` naming every problem of the first file that is missing or invalid. */
export async function loadRole(path: string): Promise<Role> {
  const chain = await readRoleChain(path);
  return roleFromLayer(chain, flattenLayers(chain.layers));
}

function roleFromLayer(chain: RoleChain, layer: PlaceLayer): Role {
  const { harness, model, thinking, worktree, hide } = layer;
  if (harness === undefined || model === undefined) {
    throw new RoleError("invalid", chain.path, ["defaults: no file of the chain sets `harness` and `model`"]);
  }
  const { categoriesFindingsAdditional } = chain;
  const hidesAnything = Object.keys(hide).length > 0;
  return {
    name: chain.name,
    path: chain.path,
    defaults: { harness, model, ...(thinking === undefined ? {} : { thinking }) },
    systemPrompt: layer.systemPrompt ?? "",
    tools: layer.tools,
    mcpServers: layer.mcpServers,
    skills: layer.skills,
    contextFiles: layer.contextFiles,
    harnessExtras: layer.harnessExtras,
    harnessContextFiles: layer.harnessContextFiles,
    serverTools: layer.serverTools,
    ...(worktree === undefined ? {} : { worktree }),
    ...(categoriesFindingsAdditional === undefined ? {} : { categoriesFindingsAdditional }),
    ...(hidesAnything ? { hide } : {}),
  };
}
