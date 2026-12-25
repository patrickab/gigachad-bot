# `src/lib/user_settings.py`

Stores each user's app settings (theme, editor, last model, enabled tools) so they follow the user to every device.

Only what the user changed is kept on the server; the web frontend fills every unset setting with its own default. Settings that belong to one device, such as panel widths and zoom, never come here.

Consumes:
- The `settings` jsonb column of the `users` table in PostgreSQL (`db/schema/0027_user_settings.sql`)

Provides:
- The schema of every per-user setting, in which None means unset
- Loading one user's settings and applying a partial change: a value stores it, null resets it to the default

Invariants:
- Unset settings are absent from the stored JSON; the frontend's defaults are in `src/frontend/lib/settings/userSettings.ts`, repeated for theme and glass in the startup script of `app/layout.tsx`, and the sandbox takes the small model while the last model is unset
- An update reads the row with `FOR UPDATE` and writes it in the same transaction, so concurrent changes to different settings are both kept

State:
- One JSON object per user in `users.settings`

Facts:
- A stored value that no longer fits the schema is dropped on read, and the next update removes it from the database: renaming a choice silently resets it for users who had it
- A nested setting such as the launch model or the enabled tools is replaced whole by an update, never merged
- The enabled tools are saved with every tool known at that time, so a default tool added later starts switched on

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)
- [`src/lib/settings_sync.py`](settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserSettings`](#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/user_settings.py:39-57` |
| [`UserSettingsStore`](#interface-UserSettingsStore) | class | ×2 | ×5 | One user's settings. | `src/lib/user_settings.py:73-93` |
| [`EnabledTools`](#interface-EnabledTools) | class | ×0 | ×0 | The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts… | `src/lib/user_settings.py:32-36` |
| [`LaunchModel`](#interface-LaunchModel) | class | ×0 | ×0 | The harness and model a new thread starts on, when it is not Pi. | `src/lib/user_settings.py:24-29` |

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/lib/user_settings.py:39-57` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

<a id="interface-UserSettingsStore"></a>

**`UserSettingsStore`** · `src/lib/user_settings.py:73-93` · class · ×2 files · ×5 uses

```python
class UserSettingsStore
```

One user's settings.

<a id="interface-EnabledTools"></a>

**`EnabledTools`** · `src/lib/user_settings.py:32-36` · class · ×0 files · ×0 uses

```python
class EnabledTools(BaseModel)
```

The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on.

<a id="interface-LaunchModel"></a>

**`LaunchModel`** · `src/lib/user_settings.py:24-29` · class · ×0 files · ×0 uses

```python
class LaunchModel(BaseModel)
```

The harness and model a new thread starts on, when it is not Pi.
