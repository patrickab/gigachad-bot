# `db/schema/0018_repositories.sql`

Creates the cached list of code folders on the host in which an agent session can start.

Walking the home directory for checkouts on each request is slow, so a sweep stores what it finds here and requests read the table; an empty table or a name it lacks starts a sweep.

Consumes:
- The sweep of the repository index library, which rewrites the rows each time

Provides:
- The folders in the order they were found: ~/git, ~/dev, then deeper checkouts, then folders added one by one

Facts:
- It belongs to the host, not to a user
- It is a cache of the disk: a row edited by hand survives the next sweep only when the scan finds no folder of its name and its path is an existing folder
- The key is the folder's name directly under ~/git and ~/dev and its path anywhere else, so of two folders of the same name in ~/git and ~/dev the one in ~/git is listed

## Directory

- [`db/schema/`](../schema.md)
