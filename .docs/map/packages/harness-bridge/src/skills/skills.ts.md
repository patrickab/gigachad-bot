# `packages/harness-bridge/src/skills/skills.ts`

Lists the user's personal skills on disk and reads one by name.

These are skills a person calls by name; no agent session loads them and no model is told about them. The library is the source folder of the user's dotfiles manager (chezmoi), one folder per skill with a `SKILL.md`.

Consumes:
- The skill folders under `~/.os/chezmoi/dot_agents/skills`, or another library folder given by the caller
- The deployed copies under `~/.agents/skills`

Provides:
- Skill names and descriptions, sorted by name; an empty list when the library folder is missing
- One skill's text without its frontmatter and the folder its relative paths refer to
- A skill's text has `\n` line ends, also when its file has `\r\n`

Invariants:
- Everything is read from disk at each call, so an edit counts at once
- Of two skills with the same name the first folder in sort order wins

Facts:
- A skill's `directory` is its deployed copy when one exists: in the source folder chezmoi's helper files carry other names than the skill's text uses
- A skill without readable frontmatter stays usable, named after its folder
- A skill that cannot be read is logged and left out; it does not fail the listing

## Directory

- [`packages/harness-bridge/src/skills/`](../skills.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/places/frontmatter.ts`](../places/frontmatter.ts.md)
- [`packages/harness-bridge/src/places/ownerFolders.ts`](../places/ownerFolders.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readSkill`](#interface-readSkill) | function | ×1 | ×1 | The skill called `name`: that of its frontmatter, else its folder's. Rejects `not_found` when the library has none.… | `packages/harness-bridge/src/skills/skills.ts:27-36` |
| [`Skill`](#interface-Skill) | type | ×0 | ×0 | `path`: the skill's file; `directory`: where relative paths in `content` start; `content`: the text below the… | `packages/harness-bridge/src/skills/skills.ts:15` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×0 | ×0 |  | `packages/harness-bridge/src/skills/skills.ts:12` |
| [`listSkills`](#interface-listSkills) | function | ×0 | ×0 | The library's skills by name; empty when the library folder does not exist. | `packages/harness-bridge/src/skills/skills.ts:18-21` |

<a id="interface-readSkill"></a>

**`readSkill`** · `packages/harness-bridge/src/skills/skills.ts:27-36` · function · ×1 files · ×1 uses

```ts
export async function readSkill(
  name: string,
  library = OWNER_SKILLS_FOLDER,
  deployed = library === OWNER_SKILLS_FOLDER ? OWNER_DEPLOYED_SKILLS_FOLDER : library,
): Promise<Skill>
```

The skill called `name`: that of its frontmatter, else its folder's. Rejects `not_found` when the library has none.
`directory` is its folder below `deployed`, or the library's own while it is not deployed.

<a id="interface-Skill"></a>

**`Skill`** · `packages/harness-bridge/src/skills/skills.ts:15` · type · ×0 files · ×0 uses

```ts
export type Skill
```

`path`: the skill's file; `directory`: where relative paths in `content` start; `content`: the text below the frontmatter.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `packages/harness-bridge/src/skills/skills.ts:12` · type · ×0 files · ×0 uses

```ts
export type SkillSummary
```

<a id="interface-listSkills"></a>

**`listSkills`** · `packages/harness-bridge/src/skills/skills.ts:18-21` · function · ×0 files · ×0 uses

```ts
export async function listSkills(library = OWNER_SKILLS_FOLDER): Promise<SkillSummary[]>
```

The library's skills by name; empty when the library folder does not exist.
