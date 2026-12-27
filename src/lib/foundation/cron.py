"""Five-field cron expressions (minute, hour, day of month, month, day of week) as slots on the clocks of a timezone.

- Lists, ranges, steps and English names (`mon`, `jan`); Sunday is 0 or 7. With both days restricted either one matches, as
  in crontab
- Daylight saving: a wall time the clocks skip runs as much later as they jump, one they repeat runs the first time only
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
import re
from typing import Self
from zoneinfo import ZoneInfo

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_WEEKDAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
_MONTH_NUMBERS = {name: number for number, name in enumerate(_MONTHS, start=1)}
_WEEKDAY_NUMBERS = {name: number for number, name in enumerate(_WEEKDAYS)}
_PART = re.compile(r"(?:(\*)|(\w+)(?:-(\w+))?)(?:/(\d+))?")
# February 29 is at most this far away.
_SEARCHED_DAYS = 8 * 366 + 1


class CronInvalid(ValueError):
    """The text is no cron expression; the message says why."""


@dataclass(frozen=True)
class Cron:
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    is_either_day: bool
    """Both days are restricted: one of them is enough."""

    @classmethod
    def parse(cls, expression: str) -> Self:
        fields = expression.lower().split()
        if len(fields) != 5:
            raise CronInvalid("it needs five fields: minute, hour, day of month, month and day of week")
        minute, hour, day, month, weekday = fields
        return cls(
            minutes=_values(minute, 0, 59),
            hours=_values(hour, 0, 23),
            days=_values(day, 1, 31),
            months=_values(month, 1, 12, _MONTH_NUMBERS),
            weekdays=frozenset(number % 7 for number in _values(weekday, 0, 7, _WEEKDAY_NUMBERS)),
            is_either_day=not day.startswith("*") and not weekday.startswith("*"),
        )

    def slots(self, after: datetime, zone: ZoneInfo) -> Iterator[datetime]:
        """The slots later than *after* in UTC, ascending; it ends when none comes within eight years."""
        first_day = after.astimezone(zone).date()
        for offset in range(_SEARCHED_DAYS):
            day = first_day + timedelta(days=offset)
            if not self._is_on(day):
                continue
            wall_times = (datetime.combine(day, time(hour, minute), zone) for hour in self.hours for minute in self.minutes)
            # A set: a skipped wall time falls on a later one's instant.
            yield from (slot for slot in sorted({wall_time.astimezone(UTC) for wall_time in wall_times}) if slot > after)

    def _is_on(self, day: date) -> bool:
        if day.month not in self.months:
            return False
        is_day, is_weekday = day.day in self.days, day.isoweekday() % 7 in self.weekdays
        return is_day or is_weekday if self.is_either_day else is_day and is_weekday


def _values(field: str, low: int, high: int, names: dict[str, int] | None = None) -> frozenset[int]:
    def number(text: str) -> int:
        if names and text in names:
            return names[text]
        if not (text.isascii() and text.isdecimal()) or not low <= int(text) <= high:
            raise CronInvalid(f"{text!r} is not between {low} and {high}")
        return int(text)

    values: set[int] = set()
    for part in field.split(","):
        match = _PART.fullmatch(part)
        if match is None:
            raise CronInvalid(f"{part!r} cannot be read")
        star, first, last, step = match.groups()
        start = low if star else number(first)
        # `5/15` counts from 5 to the end, as crontab does.
        end = number(last) if last else high if star or step else start
        if end < start:
            raise CronInvalid(f"{part!r} ends before it starts")
        if step is not None and int(step) == 0:
            raise CronInvalid(f"{part!r} has a step of zero")
        values.update(range(start, end + 1, int(step or 1)))
    return frozenset(values)
