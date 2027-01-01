# `src/lib/storage/user_settings.py`

Defines and stores the settings that follow a user to every device, such as theme, last model and enabled tools.

Only what the user changed is stored; the frontend holds the defaults.

Consumes:
- The `settings` JSON column of the `users` table

Provides:
- `UserSettings`: the schema of all per-user settings, None meaning unset
- `UserSettingsStore`: load, and update of only the fields set, None resetting one to its default

Facts:
- A stored value that no longer fits the schema, or an unknown name, is left out on read and stays stored
- An update merges top-level fields only: a nested setting such as the custom theme is replaced whole
- The update locks the user's row, so concurrent changes do not overwrite each other
- The custom theme's lightness ranges exclude middle grays, on which no text color reads well

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserSettings`](#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:67-83` |
| [`UserSettingsStore`](#interface-UserSettingsStore) | class | ×2 | ×4 |  | `src/lib/storage/user_settings.py:100-118` |
| [`CustomTheme`](#interface-CustomTheme) | class | ×0 | ×0 | The user's own colors, from which the frontend derives all others. | `src/lib/storage/user_settings.py:55-64` |
| [`DarkLevels`](#interface-DarkLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:45-47` |
| [`EnabledTools`](#interface-EnabledTools) | class | ×0 | ×0 | The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts… | `src/lib/storage/user_settings.py:24-28` |
| [`LaunchModel`](#interface-LaunchModel) | class | ×0 | ×0 | The harness and model a new thread starts on, when it is not Pi. | `src/lib/storage/user_settings.py:16-21` |
| [`LightLevels`](#interface-LightLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:50-52` |

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/lib/storage/user_settings.py:67-83` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

<a id="interface-UserSettingsStore"></a>

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:100-118` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

<a id="interface-CustomTheme"></a>

**`CustomTheme`** · `src/lib/storage/user_settings.py:55-64` · class · ×0 files · ×0 uses

```python
class CustomTheme(BaseModel)
```

The user's own colors, from which the frontend derives all others.

<a id="interface-DarkLevels"></a>

**`DarkLevels`** · `src/lib/storage/user_settings.py:45-47` · class · ×0 files · ×0 uses

```python
class DarkLevels(_SurfaceLevels)
```

<a id="interface-EnabledTools"></a>

**`EnabledTools`** · `src/lib/storage/user_settings.py:24-28` · class · ×0 files · ×0 uses

```python
class EnabledTools(BaseModel)
```

The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on.

<a id="interface-LaunchModel"></a>

**`LaunchModel`** · `src/lib/storage/user_settings.py:16-21` · class · ×0 files · ×0 uses

```python
class LaunchModel(BaseModel)
```

The harness and model a new thread starts on, when it is not Pi.

<a id="interface-LightLevels"></a>

**`LightLevels`** · `src/lib/storage/user_settings.py:50-52` · class · ×0 files · ×0 uses

```python
class LightLevels(_SurfaceLevels)
```
