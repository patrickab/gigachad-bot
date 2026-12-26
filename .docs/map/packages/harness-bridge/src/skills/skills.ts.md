# `packages/harness-bridge/src/skills/skills.ts`

Lists the user's personal skills on disk and reads one by name.

These are skills a person calls by name; no agent session loads them and no model is told about them. The library is the source folder of the user's dotfiles manager (chezmoi), one folder per skill with a `SKILL.md`.

Consumes:
- The skill folders under `~/.os/chezmoi/dot_agents/skills`, or another library folder given by the caller
- The deployed copies under `~/.agents/skills`

Provides:
- Skill names and descriptions, sorted by name; an empty list when the library folder is missing
- One skill's text without its frontmatter and the folder its relative paths refer to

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

## Imported by

- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readSkill`](#interface-readSkill) | function | ×1 | ×1 | The skill called `name`; `EngineError` `not_found` when the library has none. Its `directory` is its folder under… | `packages/harness-bridge/src/skills/skills.ts:36-45` |
| [`Skill`](#interface-Skill) | type | ×0 | ×0 | `path` is the library's file; `directory` is what relative paths in `content` refer to; `content` is the skill's text… | `packages/harness-bridge/src/skills/skills.ts:24` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×0 | ×0 |  | `packages/harness-bridge/src/skills/skills.ts:21` |
| [`listSkills`](#interface-listSkills) | function | ×0 | ×0 | The library's skills by name; empty when the library folder does not exist. | `packages/harness-bridge/src/skills/skills.ts:27-30` |

<a id="interface-readSkill"></a>

**`readSkill`** · `packages/harness-bridge/src/skills/skills.ts:36-45` · function · ×1 files · ×1 uses

```ts
export async function readSkill(
  name: string,
  library = DEFAULT_LIBRARY,
  deployed = library === DEFAULT_LIBRARY ? DEPLOYED_LIBRARY : library,
): Promise<Skill>
```

The skill called `name`; `EngineError` `not_found` when the library has none.
Its `directory` is its folder under `deployed`, or the library's own while it is not deployed.

<a id="interface-Skill"></a>

**`Skill`** · `packages/harness-bridge/src/skills/skills.ts:24` · type · ×0 files · ×0 uses

```ts
export type Skill
```

`path` is the library's file; `directory` is what relative paths in `content` refer to; `content` is the skill's text without its frontmatter.

<a id="interface-SkillSummary"></a>

**`SkillSummary`** · `packages/harness-bridge/src/skills/skills.ts:21` · type · ×0 files · ×0 uses

```ts
export type SkillSummary
```

<a id="interface-listSkills"></a>

**`listSkills`** · `packages/harness-bridge/src/skills/skills.ts:27-30` · function · ×0 files · ×0 uses

```ts
export async function listSkills(library = DEFAULT_LIBRARY): Promise<SkillSummary[]>
```

The library's skills by name; empty when the library folder does not exist.
