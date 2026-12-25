# `packages/harness-bridge/src/skills`

Looks up the user's personal skills on disk, so a person can list them and call one by name.

A skill is a folder with a `SKILL.md` instruction text. The library is the source folder of the user's dotfiles, managed with chezmoi (a dotfile manager that deploys renamed copies), unless the caller names another folder. Each call reads the library again, so an edit counts at once. The text comes from the library, but the folder its relative paths refer to is the deployed copy when there is one, because chezmoi stores helper files under other names in the source. An unreadable skill is logged and left out without failing the listing.

## Boundaries

- The code here announces no skill to a model and loads none into an agent session; the backend puts a skill's text into a thread's message when that message opens with `/skill:<name>`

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
