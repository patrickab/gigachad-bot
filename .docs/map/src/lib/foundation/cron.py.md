# `src/lib/foundation/cron.py`

Parses five-field cron expressions and computes when they next fall due in a given timezone.

Provides:
- `Cron.parse`, raising `CronInvalid` with the reason, and `Cron.slots`, the later times in UTC in ascending order
- Lists, ranges, steps and English month and weekday names; Sunday is 0 or 7
- With both day of month and weekday restricted, either one matches, as in crontab
- Daylight saving: a skipped wall time runs as much later as the clocks jump, a repeated one runs the first time only

Facts:
- `slots` searches a fixed span of about eight years from `after`, so the iterator ends there even for an expression with further slots
- `5/15` counts from 5 to the end of the field's range

## Directory

- [`src/lib/foundation/`](../foundation.md)

## Imported by

- [`src/lib/threads/scheduled_tasks.py`](../threads/scheduled_tasks.py.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Cron`](#interface-Cron) | class | ×1 | ×1 |  | `src/lib/foundation/cron.py:29-67` |
| [`CronInvalid`](#interface-CronInvalid) | class | ×1 | ×1 | The text is no cron expression, the message says why. | `src/lib/foundation/cron.py:24-25` |

<a id="interface-Cron"></a>

**`Cron`** · `src/lib/foundation/cron.py:29-67` · class · ×1 files · ×1 uses

```python
class Cron
```

<a id="interface-CronInvalid"></a>

**`CronInvalid`** · `src/lib/foundation/cron.py:24-25` · class · ×1 files · ×1 uses

```python
class CronInvalid(ValueError)
```

The text is no cron expression, the message says why.
