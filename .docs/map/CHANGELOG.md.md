# `CHANGELOG.md`

Generated log of what landed on the default branch, newest day first, telling what each change means for the user.

It answers what changed recently and why. The agent factory adds entries as it merges work, so it is history and not a description of how the app behaves now.

Consumes:
- The agent factory's changelog entries for default-branch merges, committed to this file while `changelog: true` is set in `factory.yaml` (stated by the file's own entries)

Provides:
- One `# <date>` section per day, newest first, holding one `## <commit subject>` entry per logged change
- Each entry names its origin in italics (interactive session, brainstorm plan, factory task or direct commit); many add user-facing bullets and a collapsed `What changed` block with breaking changes, new settings and migration steps

Facts:
- The header forbids editing by hand
- Later entries reverse or replace earlier ones (features removed, names and settings changed), so an entry is not proof of current behaviour: check the source
- Coverage is not complete: a missing entry does not block a merge, and several entries are only a title
- The file is very large: search it by keyword or read from the top instead of reading it whole
- Manual one-time steps after a change (service restarts, machine settings, promotions) are often recorded only in that change's entry text here, beside whatever docs it names

## Directory

- [`.`](../module-map.md)
