# `src/lib/user_settings.py`

Per-user settings: what follows a user to every device, kept in the `users.settings` jsonb column.

## Directory

- [`src/lib/`](../lib.md)

## Imported by

- [`src/backend/routes/config.py`](../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../backend/routes/deps.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserSettingsStore`](#interface-UserSettingsStore) | class | ×2 | ×4 | One user's settings. | `src/lib/user_settings.py:69-89` |
| [`UserSettings`](#interface-UserSettings) | class | ×1 | ×5 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/user_settings.py:38-53` |
| [`EnabledTools`](#interface-EnabledTools) | class | ×0 | ×0 | The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts… | `src/lib/user_settings.py:31-35` |
| [`LaunchModel`](#interface-LaunchModel) | class | ×0 | ×0 | The harness and model a new thread starts on, when it is not Pi. | `src/lib/user_settings.py:23-28` |

<a id="interface-UserSettingsStore"></a>

**`UserSettingsStore`** · `src/lib/user_settings.py:69-89` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

One user's settings.

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/lib/user_settings.py:38-53` · class · ×1 files · ×5 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

<a id="interface-EnabledTools"></a>

**`EnabledTools`** · `src/lib/user_settings.py:31-35` · class · ×0 files · ×0 uses

```python
class EnabledTools(BaseModel)
```

The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on.

<a id="interface-LaunchModel"></a>

**`LaunchModel`** · `src/lib/user_settings.py:23-28` · class · ×0 files · ×0 uses

```python
class LaunchModel(BaseModel)
```

The harness and model a new thread starts on, when it is not Pi.
