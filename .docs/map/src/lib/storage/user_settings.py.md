# `src/lib/storage/user_settings.py`

Defines and stores the settings that follow a user to every device, such as theme, last model and enabled tools.

Only what the user changed is stored; the frontend holds the defaults.

Consumes:
- The `settings` JSON column of the `users` table
- The user's change log, through which their devices learn which settings changed

Provides:
- `UserSettings`: the schema of all per-user settings, None meaning unset
- `UserSettingsStore`: load, and update of only the fields set, None resetting one to its default
- The one write of the settings column that also logs a change of kind `setting` per named setting, used by the store and by the sync between hosts

Invariants:
- The caller of that write holds the user's row locked in the same transaction

Facts:
- A stored value that no longer fits the schema, or an unknown name, is left out on read and stays stored
- An update merges top-level fields only: a nested setting such as the custom theme is replaced whole
- The update locks the user's row, so concurrent changes do not overwrite each other
- Every field named in an update is logged, also when its value did not change; a reset is logged as `delete`
- The custom theme's lightness ranges exclude middle grays, on which no text color reads well

## Directory

- [`src/lib/storage/`](../storage.md)

## Imports

- [`src/lib/storage/changes.py`](changes.py.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserSettings`](#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:71-91` |
| [`UserSettingsStore`](#interface-UserSettingsStore) | class | ×2 | ×4 |  | `src/lib/storage/user_settings.py:115-132` |
| [`write_settings`](#interface-write_settings) | function | ×1 | ×1 | Replace the user's stored settings in the caller's transaction, which locked them, and tell the user's devices what… | `src/lib/storage/user_settings.py:108-112` |
| [`CustomTheme`](#interface-CustomTheme) | class | ×0 | ×0 | The user's own colors, from which the frontend derives all others. | `src/lib/storage/user_settings.py:59-68` |
| [`DarkLevels`](#interface-DarkLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:49-51` |
| [`EnabledTools`](#interface-EnabledTools) | class | ×0 | ×0 | The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts… | `src/lib/storage/user_settings.py:28-32` |
| [`LaunchModel`](#interface-LaunchModel) | class | ×0 | ×0 | The harness and model a new thread starts on, when it is not Pi. | `src/lib/storage/user_settings.py:20-25` |
| [`LightLevels`](#interface-LightLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:54-56` |

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/lib/storage/user_settings.py:71-91` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

<a id="interface-UserSettingsStore"></a>

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:115-132` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

<a id="interface-write_settings"></a>

**`write_settings`** · `src/lib/storage/user_settings.py:108-112` · function · ×1 files · ×1 uses

```python
def write_settings(connection: Connection, scope: UserScope, settings: dict[str, Any], changed_names: Iterable[str]) -> None
```

Replace the user's stored settings in the caller's transaction, which locked them, and tell the user's devices what changed.

<a id="interface-CustomTheme"></a>

**`CustomTheme`** · `src/lib/storage/user_settings.py:59-68` · class · ×0 files · ×0 uses

```python
class CustomTheme(BaseModel)
```

The user's own colors, from which the frontend derives all others.

<a id="interface-DarkLevels"></a>

**`DarkLevels`** · `src/lib/storage/user_settings.py:49-51` · class · ×0 files · ×0 uses

```python
class DarkLevels(_SurfaceLevels)
```

<a id="interface-EnabledTools"></a>

**`EnabledTools`** · `src/lib/storage/user_settings.py:28-32` · class · ×0 files · ×0 uses

```python
class EnabledTools(BaseModel)
```

The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on.

<a id="interface-LaunchModel"></a>

**`LaunchModel`** · `src/lib/storage/user_settings.py:20-25` · class · ×0 files · ×0 uses

```python
class LaunchModel(BaseModel)
```

The harness and model a new thread starts on, when it is not Pi.

<a id="interface-LightLevels"></a>

**`LightLevels`** · `src/lib/storage/user_settings.py:54-56` · class · ×0 files · ×0 uses

```python
class LightLevels(_SurfaceLevels)
```
