# `packages/harness-bridge/src/skills/skills.ts`

The user's own skill library: skills a person calls by name, which no agent session loads and no model is told of.

## Directory

- [`packages/harness-bridge/src/skills/`](../skills.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Skill`](#interface-Skill) | type | ×0 | ×0 | `path` is the library's file; `directory` is what relative paths in `content` refer to; `content` is the skill's text… | `packages/harness-bridge/src/skills/skills.ts:24` |
| [`SkillSummary`](#interface-SkillSummary) | type | ×0 | ×0 |  | `packages/harness-bridge/src/skills/skills.ts:21` |
| [`listSkills`](#interface-listSkills) | function | ×0 | ×0 | The library's skills by name; empty when the library folder does not exist. | `packages/harness-bridge/src/skills/skills.ts:27-30` |
| [`readSkill`](#interface-readSkill) | function | ×0 | ×0 | The skill called `name`; `EngineError` `not_found` when the library has none. Its `directory` is its folder under… | `packages/harness-bridge/src/skills/skills.ts:36-45` |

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

<a id="interface-readSkill"></a>

**`readSkill`** · `packages/harness-bridge/src/skills/skills.ts:36-45` · function · ×0 files · ×0 uses

```ts
export async function readSkill(
  name: string,
  library = DEFAULT_LIBRARY,
  deployed = library === DEFAULT_LIBRARY ? DEPLOYED_LIBRARY : library,
): Promise<Skill>
```

The skill called `name`; `EngineError` `not_found` when the library has none.
Its `directory` is its folder under `deployed`, or the library's own while it is not deployed.
