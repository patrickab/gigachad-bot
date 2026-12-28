# `packages/harness-bridge/src/places/ownerFolders.ts`

Names the folders where the owner keeps agents, prompts and skills, used when a caller names no other.

Consumes:
- The source folder of chezmoi (the owner's dotfile manager) and its deployed copy under `~/.agents`

Provides:
- The default folders of the owner's agents, prompts, skills and deployed skills

Facts:
- The defaults are chezmoi's source folders, whose helper files carry other names than the deployed copies; only skills also name the deployed folder

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imported by

- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](../skills/skills.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OWNER_AGENTS_FOLDER`](#interface-OWNER_AGENTS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:8` |
| [`OWNER_DEPLOYED_SKILLS_FOLDER`](#interface-OWNER_DEPLOYED_SKILLS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:11` |
| [`OWNER_PROMPTS_FOLDER`](#interface-OWNER_PROMPTS_FOLDER) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/ownerFolders.ts:9` |
| [`OWNER_SKILLS_FOLDER`](#interface-OWNER_SKILLS_FOLDER) | constant | ×1 | ×3 |  | `packages/harness-bridge/src/places/ownerFolders.ts:10` |

<a id="interface-OWNER_AGENTS_FOLDER"></a>

**`OWNER_AGENTS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:8` · constant · ×1 files · ×1 uses

```ts
export const OWNER_AGENTS_FOLDER
```

<a id="interface-OWNER_DEPLOYED_SKILLS_FOLDER"></a>

**`OWNER_DEPLOYED_SKILLS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:11` · constant · ×1 files · ×1 uses

```ts
export const OWNER_DEPLOYED_SKILLS_FOLDER
```

<a id="interface-OWNER_PROMPTS_FOLDER"></a>

**`OWNER_PROMPTS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:9` · constant · ×1 files · ×1 uses

```ts
export const OWNER_PROMPTS_FOLDER
```

<a id="interface-OWNER_SKILLS_FOLDER"></a>

**`OWNER_SKILLS_FOLDER`** · `packages/harness-bridge/src/places/ownerFolders.ts:10` · constant · ×1 files · ×3 uses

```ts
export const OWNER_SKILLS_FOLDER
```
