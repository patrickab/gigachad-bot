# `src/lib/storage/user_settings.py`

Per-user settings: what follows a user to every device, kept in the `users.settings` jsonb column.

## Directory

- [`src/lib/storage/`](../storage.md)

## Imported by

- [`src/backend/routes/config.py`](../../backend/routes/config.py.md)
- [`src/backend/routes/deps.py`](../../backend/routes/deps.py.md)
- [`src/lib/machine_sync/settings_sync.py`](../machine_sync/settings_sync.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`UserSettings`](#interface-UserSettings) | class | ×2 | ×8 | Every per-user setting; None means unset, the frontend's default applies. | `src/lib/storage/user_settings.py:75-94` |
| [`UserSettingsStore`](#interface-UserSettingsStore) | class | ×2 | ×4 | One user's settings. | `src/lib/storage/user_settings.py:110-130` |
| [`CustomTheme`](#interface-CustomTheme) | class | ×0 | ×0 | The user's own colors; the frontend derives every color from these (`src/frontend/lib/theme/customTheme.ts`). | `src/lib/storage/user_settings.py:63-72` |
| [`DarkLevels`](#interface-DarkLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:53-55` |
| [`EnabledTools`](#interface-EnabledTools) | class | ×0 | ×0 | The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts… | `src/lib/storage/user_settings.py:32-36` |
| [`LaunchModel`](#interface-LaunchModel) | class | ×0 | ×0 | The harness and model a new thread starts on, when it is not Pi. | `src/lib/storage/user_settings.py:24-29` |
| [`LightLevels`](#interface-LightLevels) | class | ×0 | ×0 |  | `src/lib/storage/user_settings.py:58-60` |

<a id="interface-UserSettings"></a>

**`UserSettings`** · `src/lib/storage/user_settings.py:75-94` · class · ×2 files · ×8 uses

```python
class UserSettings(BaseModel)
```

Every per-user setting; None means unset, the frontend's default applies.

<a id="interface-UserSettingsStore"></a>

**`UserSettingsStore`** · `src/lib/storage/user_settings.py:110-130` · class · ×2 files · ×4 uses

```python
class UserSettingsStore
```

One user's settings.

<a id="interface-CustomTheme"></a>

**`CustomTheme`** · `src/lib/storage/user_settings.py:63-72` · class · ×0 files · ×0 uses

```python
class CustomTheme(BaseModel)
```

The user's own colors; the frontend derives every color from these (`src/frontend/lib/theme/customTheme.ts`).

<a id="interface-DarkLevels"></a>

**`DarkLevels`** · `src/lib/storage/user_settings.py:53-55` · class · ×0 files · ×0 uses

```python
class DarkLevels(_SurfaceLevels)
```

<a id="interface-EnabledTools"></a>

**`EnabledTools`** · `src/lib/storage/user_settings.py:32-36` · class · ×0 files · ×0 uses

```python
class EnabledTools(BaseModel)
```

The chat tools enabled for new chats, and every tool known when they were saved, so a newly added default tool starts on.

<a id="interface-LaunchModel"></a>

**`LaunchModel`** · `src/lib/storage/user_settings.py:24-29` · class · ×0 files · ×0 uses

```python
class LaunchModel(BaseModel)
```

The harness and model a new thread starts on, when it is not Pi.

<a id="interface-LightLevels"></a>

**`LightLevels`** · `src/lib/storage/user_settings.py:58-60` · class · ×0 files · ×0 uses

```python
class LightLevels(_SurfaceLevels)
```
