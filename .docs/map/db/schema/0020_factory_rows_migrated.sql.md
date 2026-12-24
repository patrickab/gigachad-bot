# `db/schema/0020_factory_rows_migrated.sql`

Marks which old factory rows have moved from the database into the factory's own store.

No code moves rows any more. The tables stay, which keeps rows readable that could not be moved.

Consumes:
- The factory tables, or their renamed copies left by an earlier build

Provides:
- A mark per row, which no code reads or sets any more

Facts:
- An empty mark means still to move; a set one means moved or logged as never movable
- It handles two starting states: where an earlier build had renamed the tables, it renames them back and marks every row
- Shares its number with 0020_share_links.sql; the two do not touch the same tables

## Directory

- [`db/schema/`](../schema.md)
