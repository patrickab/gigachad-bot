# `packages/harness-bridge/src/skills`

Looks up the user's personal skills on disk, so a person can list them and call one by name.

A skill is a folder with a `SKILL.md` instruction text. No agent session loads these skills and no model is told of them: they take effect only when a person names one. The library is the source folder of the user's dotfiles, managed with chezmoi (a dotfile manager that deploys renamed copies). Each call reads the whole library again, so an edit counts at once. A skill's text comes from the library, while the folder its relative paths refer to is the deployed copy when there is one, because chezmoi stores helper files under other names in the source. An unreadable skill is logged and left out without failing the others; asking for an unknown name is answered as not found.

## Boundaries

- Skills found here are never announced to a model or loaded into an agent session; only a person calls them by name

## Where to change

- Change where the skill library or its deployed copies are looked for: `packages/harness-bridge/src/skills/skills.ts`
- Read more fields from a skill's frontmatter: `packages/harness-bridge/src/skills/skills.ts`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`skills.ts`](skills/skills.ts.md) | Lists the user's personal skills on disk and reads one by name. |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
