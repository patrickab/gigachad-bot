# `db/schema/0019_user_animated_background.sql`

Superseded column for one user preference, the animated background; general user settings replaced it.

Consumes:
- The users table

Provides:
- The value 0027_user_settings.sql carries over before it drops the column

Facts:
- The column does not exist in a current database

## Directory

- [`db/schema/`](../schema.md)
