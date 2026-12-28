"""A user's stored chats: load, save, list, search, move, branch, merge and delete them.

- No operation loses a turn another device stored meanwhile, except a save that names no expected revision
- A stored chat that cannot be read is never replaced or removed, except by deleting it
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
from pathlib import PurePosixPath
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote
import uuid

from lib.storage.data_store import ABSENT, DataStore, Meta, Revision, StorageConflictError, StorageNotFoundError, validate_key
from lib.storage.json_docs import JsonDocs
from lib.storage.storage_namespace import CHAT, MEMORY, META_JSON, PROJECT_JSON, library_pdf, project_json, upload_id

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from datetime import datetime

    from lib.content.references import Released


# Tries of a guarded read-modify-write before it gives up, one per concurrent writer.
GUARDED_ATTEMPTS = 10


class ParentDiverged(ValueError):
    """The parent chat gained pairs after the branch point, so a merge would interleave histories."""


@dataclass
class Chat:
    """A stored chat. Files of older versions hold a bare message list."""

    messages: list[dict[str, Any]]
    chat_id: str | None = None
    title: str | None = None
    usage: dict[str, Any] | None = None
    parent_id: str | None = None
    branch_message_idx: int | None = None
    children: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_raw(cls, raw: dict[str, Any] | list[Any]) -> "Chat":
        if isinstance(raw, list):
            return cls(messages=raw)
        return cls(
            messages=raw.get("messages", []),
            chat_id=raw.get("chat_id"),
            title=raw.get("title"),
            usage=raw.get("usage"),
            parent_id=raw.get("parent_id"),
            branch_message_idx=raw.get("branch_message_idx"),
            children=raw.get("children", []),
        )

    def as_dict(self) -> dict[str, Any]:
        return dict(vars(self))

    @property
    def qa_count(self) -> int:
        """Number of questions, answered or not."""
        return sum(m.get("role") == "user" for m in self.messages)


@dataclass
class ChatTxn:
    """The writes and deletes of one operation, committed together."""

    writes: dict[str, dict[str, Any]] = field(default_factory=dict)
    deletes: list[str] = field(default_factory=list)
    # A write or delete of one of these keys fails the commit unless it still has this revision.
    expected: dict[str, Revision] = field(default_factory=dict)
    # The revision each moved chat had at its old key: counting on from it, no revision read before the move matches a later state.
    continued: dict[str, Revision] = field(default_factory=dict)


class ChatStore:
    """The chats of one user, addressed by their file name below the chat root."""

    def __init__(self, *, data_store: DataStore) -> None:
        self._docs = JsonDocs(data_store)
        self._chat_id_index: dict[str, str] | None = None

    @property
    def docs(self) -> JsonDocs:
        return self._docs

    @staticmethod
    def _key(filename: str) -> str:
        return validate_key(f"{CHAT}/{filename}")

    @staticmethod
    def _rel(key: str) -> str:
        return str(PurePosixPath(key).relative_to(CHAT))

    def _project_slug(self, key: str) -> str | None:
        """Slug of the project whose directory holds *key*, None for chats outside a project."""
        parts = PurePosixPath(key).relative_to(CHAT).parts
        if len(parts) < 2 or not self._docs.exists(project_json(parts[0])):
            return None
        return parts[0]

    def _read(self, key: str) -> tuple[Chat | None, Revision | None]:
        """The chat at *key* and the revision that guards its rewrite: (None, `ABSENT`) when missing, (None, None) when unreadable."""
        try:
            raw, revision = self._docs.read_with_revision(key)
        except StorageNotFoundError:
            return None, ABSENT
        except ValueError:
            return None, None
        if not isinstance(raw, (dict, list)):
            return None, None
        return Chat.from_raw(raw), revision

    def _read_for(self, txn: ChatTxn, key: str) -> Chat | None:
        """The chat at *key*, None when it is missing or unreadable.

        If *txn* writes or deletes a readable or missing chat, its commit fails when that chat changed since.
        """
        chat, revision = self._read(key)
        if revision is not None:
            txn.expected[key] = revision
        return chat

    def _unreadable(self, key: str) -> ValueError:
        return ValueError(f"The stored chat {self._rel(key)} cannot be read and was left unchanged")

    def _move_refusal(self, txn: ChatTxn, key: str) -> Exception:
        """Why a move stops at the chat *key* that *txn* could not read: deleted meanwhile is a conflict, else unreadable."""
        if txn.expected.get(key) == ABSENT:
            return StorageConflictError(f"{key} was deleted on another device")
        return self._unreadable(key)

    def _find(self, chat_id: str) -> str | None:
        if self._chat_id_index is None:
            self._chat_id_index = {}
            # Listing order, so a duplicated ID resolves to the last chat listed.
            for key, meta in self._metas(CHAT, _is_chat_key).items():
                if meta and meta["chat_id"]:
                    self._chat_id_index[meta["chat_id"]] = key
        return self._chat_id_index.get(chat_id)

    def invalidate_index(self) -> None:
        self._chat_id_index = None

    def _reindex(self, writes: dict[str, dict[str, Any]], deletes: Sequence[str]) -> None:
        if self._chat_id_index is None:
            return
        touched = set(deletes) | set(writes)
        self._chat_id_index = {chat_id: key for chat_id, key in self._chat_id_index.items() if key not in touched}
        for key, data in writes.items():
            if key not in deletes and data.get("chat_id") and _is_chat_key(key):
                self._chat_id_index[data["chat_id"]] = key

    def _commit(self, txn: ChatTxn) -> None:
        """Apply *txn* as a whole. Raises StorageConflictError when a chat it writes or deletes changed since it was read."""
        meta = {key: m for key, data in txn.writes.items() if _is_chat_key(key) and (m := _tree_meta(data)) is not None}
        self._docs.apply(txn.writes.items(), txn.deletes, meta=meta, expected=txn.expected, continued=txn.continued)
        self._reindex(txn.writes, txn.deletes)

    def _on_stored_chats[T](self, operation: Callable[[], T]) -> T:
        """Run *operation*, again from its reads after each conflict with another writer."""
        for _ in range(GUARDED_ATTEMPTS):
            try:
                return operation()
            except StorageConflictError:
                # The other writer may have moved or deleted a chat
                self.invalidate_index()
        raise StorageConflictError("The chat or its project kept changing on another device; try again")

    def load(self, filename: str) -> dict[str, Any] | None:
        """The chat with its revision, None when it is missing or unreadable."""
        chat, revision = self._read(self._key(filename))
        if chat is None or revision is None:
            return None
        return {**chat.as_dict(), "revision": revision.token}

    def save(self, filename: str, data: dict[str, Any] | None = None) -> dict[str, str]:
        """Store the fields *data* sets over those of the stored chat.

        Raises ValueError for a file that holds another chat or cannot be read.

        With an `expected_revision` in *data*, raises StorageConflictError unless the stored chat still has that revision.
        """
        key = self._key(filename)
        expected_revision = data.get("expected_revision") if data else None
        if expected_revision is not None:
            revision = self._save_over(key, data, Revision(expected_revision))
        else:
            revision = self._on_stored_chats(lambda: self._save_over(key, data))
        return {"status": "ok", "filename": str(filename), "revision": revision.token}

    def _save_over(self, key: str, data: dict[str, Any] | None, expected: Revision | None = None) -> Revision:
        existing, stored_revision = self._read(key)
        if stored_revision is None:
            raise self._unreadable(key)
        saved_chat_id = data.get("chat_id") if data else None
        if existing and existing.chat_id and saved_chat_id is not None and saved_chat_id != existing.chat_id:
            raise ValueError("Chat ID mismatch")
        if expected is not None and expected != stored_revision:
            raise StorageConflictError(f"{key} changed on another device; reload before saving")
        payload = _build_payload(data, existing.as_dict() if existing else None)
        meta = _tree_meta(payload) if _is_chat_key(key) else None
        revision = self._docs.write(key, payload, expected=stored_revision, meta=meta)
        self._reindex({key: payload}, [])
        return revision

    def delete(self, filename: str, *, released: Released | None = None) -> dict[str, str]:
        """Delete a chat, or a folder with every chat in it, and record in *released* what they used."""
        key = self._key(filename)
        if not self._docs.exists(key):
            raise FileNotFoundError(filename)
        if self._docs.is_dir(key):
            if released is not None:
                self.release_chats_under(key, self._project_slug(f"{key}/_"), released)
            self._docs.delete(key, recursive=True)
            self.invalidate_index()
        self._delete_nodes(lambda txn: {key: self._read_for(txn, key)}, released)
        return {"status": "ok"}

    def cascade_delete(self, filename: str, *, released: Released | None = None) -> dict[str, Any]:
        """Delete a chat and all its descendants, and record in *released* what they used."""
        root = self._key(filename)
        if not self._docs.exists(root):
            raise FileNotFoundError(filename)

        def conversation(txn: ChatTxn) -> dict[str, Chat | None]:
            chat = self._read_for(txn, root)
            return {root: chat, **(self._descendants(txn, chat) if chat else {})}

        deleted = self._delete_nodes(conversation, released)
        return {"status": "ok", "deleted": [self._rel(key) for key in deleted]}

    def release_chats_under(self, directory: str, slug: str | None, released: Released) -> None:
        """Record in *released* what the chats stored under the storage key *directory* use. To be called before they are deleted."""
        for meta in self._metas(directory, _is_chat_key).values():
            _record_released(released, slug, meta)

    def _delete_nodes(self, read_nodes: Callable[[ChatTxn], dict[str, Chat | None]], released: Released | None) -> list[str]:
        """Delete the chats *read_nodes* finds, also from their parents and project tabs, and return their keys."""

        def delete() -> tuple[dict[str, Chat | None], dict[str, str | None]]:
            txn = ChatTxn()
            nodes = read_nodes(txn)
            slugs = {key: self._project_slug(key) for key in nodes}
            self._stage_deletion(txn, nodes, slugs)
            self._commit(txn)
            return nodes, slugs

        nodes, slugs = self._on_stored_chats(delete)
        if released is not None:
            for key, chat in nodes.items():
                if chat:
                    _record_released(released, slugs[key], _tree_meta(chat.as_dict()))
        return list(nodes)

    def _stage_deletion(self, txn: ChatTxn, nodes: dict[str, Chat | None], slugs: dict[str, str | None]) -> None:
        txn.deletes = [key for key in nodes if txn.expected.get(key) != ABSENT]
        for key, chat in nodes.items():
            if chat and chat.chat_id:
                parent_key = self._find(chat.parent_id) if chat.parent_id else None
                if parent_key and parent_key not in nodes:
                    self._stage_detach(txn, parent_key, chat.chat_id)
            if slug := slugs[key]:
                self._stage_tab_removal(txn, slug, PurePosixPath(key).name)

    def _stage_detach(self, txn: ChatTxn, parent_key: str, child_chat_id: str) -> None:
        parent = txn.writes.get(parent_key)
        if parent is None:
            chat = self._read_for(txn, parent_key)
            if chat is None:
                return
            parent = chat.as_dict()
        parent["children"] = [c for c in parent["children"] if c.get("chat_id") != child_chat_id]
        txn.writes[parent_key] = parent

    def _stage_tab_removal(self, txn: ChatTxn, slug: str, filename: str) -> None:
        """Drop the tab of *filename* from its project. An unreadable `project.json` stays as it is."""
        key = project_json(slug)
        project = txn.writes.get(key)
        if project is None:
            try:
                project, revision = self._docs.read_with_revision(key)
            except (StorageNotFoundError, ValueError):
                return
            if not isinstance(project, dict):
                return
            txn.expected[key] = revision
        project["tabs"] = [t for t in project.get("tabs", []) if t.get("filename") != filename]
        txn.writes[key] = project

    def move(self, filename: str, target_dir: str) -> dict[str, Any]:
        """Move a chat into the project *target_dir*, empty for none. A root chat takes its descendants along.

        - A chat whose name is taken there gets a numeric suffix
        - Raises ValueError and moves nothing when a chat it would move or rewrite cannot be read
        - `new_paths` in the answer holds the new path of every chat that moved by its old one
        """
        return self._on_stored_chats(lambda: self._move(filename, target_dir))

    def _move(self, filename: str, target_dir: str) -> dict[str, Any]:
        src = self._key(filename)
        if not self._docs.exists(src):
            raise FileNotFoundError(filename)
        txn = ChatTxn()
        chat = self._read_for(txn, src)
        if chat is None:
            raise self._move_refusal(txn, src)
        if target_dir and not self._docs.exists(f"{self._key(target_dir)}/{PROJECT_JSON}"):
            raise ValueError(f"'{target_dir}' is not a project")
        dst_dir = self._key(target_dir) if target_dir else CHAT
        new_paths: dict[str, str] = {}

        if chat.parent_id is None and chat.children:
            for child_key, child in self._descendants(txn, chat).items():
                if child is None:
                    raise self._move_refusal(txn, child_key)
                is_already_there = f"{dst_dir}/{PurePosixPath(child_key).name}" == child_key
                if is_already_there:
                    txn.writes[child_key] = _build_payload(child.as_dict())
                else:
                    new_paths[self._rel(child_key)] = self._rel(self._stage_move(txn, child_key, child, dst_dir))

        new_path = self._rel(self._stage_move(txn, src, chat, dst_dir))
        new_paths[self._rel(src)] = new_path
        self._commit(txn)
        return {"status": "ok", "new_path": new_path, "new_paths": new_paths}

    def _stage_move(self, txn: ChatTxn, source: str, chat: Chat, directory: str) -> str:
        """Move *chat* from *source* to a free key in *directory* and return that key."""
        target = self._free_key(txn, directory, PurePosixPath(source).name)
        self._stage_new(txn, target, _build_payload(chat.as_dict()))
        txn.continued[target] = txn.expected[source]
        txn.deletes.append(source)
        return target

    @staticmethod
    def _stage_new(txn: ChatTxn, key: str, data: dict[str, Any]) -> None:
        """Write *data* to the free *key*. A chat stored there meanwhile is a conflict, never replaced."""
        txn.writes[key] = data
        txn.expected[key] = ABSENT

    def _free_key(self, txn: ChatTxn, directory: str, name: str) -> str:
        """`directory/name`, or the first free `stem-N.suffix` (N from 2) when it is stored or already planned."""
        stem, suffix = PurePosixPath(name).stem, PurePosixPath(name).suffix
        candidate, n = f"{directory}/{name}", 2
        while candidate in txn.writes or self._docs.exists(candidate):
            candidate = f"{directory}/{stem}-{n}{suffix}"
            n += 1
        return candidate

    def branch(self, parent_file: str, branch_message_idx: int) -> dict[str, Any]:
        """Copy the chat up to and including pair *branch_message_idx* into a new child chat."""
        return self._on_stored_chats(lambda: self._branch(parent_file, branch_message_idx))

    def _branch(self, parent_file: str, branch_message_idx: int) -> dict[str, Any]:
        parent_key = self._key(parent_file)
        if not self._docs.exists(parent_key):
            raise FileNotFoundError(parent_file)
        txn = ChatTxn()
        parent = self._read_for(txn, parent_key)
        if parent is None:
            raise ValueError("Failed to read parent chat history")
        if branch_message_idx < 0 or branch_message_idx > parent.qa_count:
            raise ValueError(f"branch_message_idx {branch_message_idx} out of range")
        kept_message_count = 2 * (branch_message_idx + 1)
        child_chat_id = uuid.uuid4().hex[:12]
        child_filename = self._next_branch_filename(parent_key, parent_file)
        child_key = self._key(child_filename)
        parent.children.append({"chat_id": child_chat_id, "branch_message_idx": branch_message_idx})
        child: dict[str, Any] = {
            "messages": parent.messages[:kept_message_count],
            "parent_id": parent.chat_id,
            "branch_message_idx": branch_message_idx,
            "children": [],
        }
        if parent.chat_id:
            child["chat_id"] = child_chat_id
        if parent.title:
            child["title"] = parent.title
        self._docs.mkdir(str(PurePosixPath(child_key).parent))
        txn.writes[parent_key] = parent.as_dict()
        self._stage_new(txn, child_key, child)
        self._commit(txn)
        return {"status": "ok", "child_file": child_filename, "chat_id": child_chat_id}

    def merge(self, child_file: str, *, released: Released | None = None) -> dict[str, Any]:
        """Fold a branch back into its parent, which also takes over the branch's own children, and delete it.

        - The parent keeps its messages and gains the branch's from where the two histories differ
        - Raises ParentDiverged when the parent went on after the branch point
        - Raises ValueError and changes nothing when a chat it would rewrite cannot be read
        """
        return self._on_stored_chats(lambda: self._merge(child_file, released))

    def _merge(self, child_file: str, released: Released | None) -> dict[str, Any]:
        child_key = self._key(child_file)
        if not self._docs.exists(child_key):
            raise FileNotFoundError(child_file)
        txn = ChatTxn(deletes=[child_key])
        child = self._read_for(txn, child_key)
        if child is None:
            raise ValueError("Failed to read child chat history")
        if not child.parent_id:
            raise ValueError("Cannot merge a root conversation")
        parent_key = self._find(child.parent_id)
        if parent_key is None:
            raise FileNotFoundError("Parent chat history not found")
        parent = self._read_for(txn, parent_key)
        if parent is None:
            raise ValueError("Failed to read parent chat history")
        branch_idx = child.branch_message_idx
        if branch_idx is None:
            raise ValueError("Child has no branch_message_idx")
        if _has_parent_diverged(parent.qa_count, branch_idx):
            raise ParentDiverged("Parent has diverged past the branch point")
        shared_count = _shared_message_count(parent.messages, child.messages)
        shared_pairs = shared_count // 2
        added_pairs = (len(parent.messages) - shared_count) // 2
        parent.messages = parent.messages + child.messages[shared_count:]
        # Children of the merged child move up to the parent and keep their pair, behind the pairs only the parent had.
        for sub_ref in child.children:
            sub_key = self._find(sub_ref.get("chat_id", ""))
            sub = self._read_for(txn, sub_key) if sub_key else None
            if sub_key and sub is None and txn.expected.get(sub_key) != ABSENT:
                raise self._unreadable(sub_key)
            if sub:
                sub_idx = sub_ref.get("branch_message_idx", 0)
                if sub_idx >= shared_pairs:
                    sub_idx += added_pairs
                sub.parent_id = parent.chat_id
                sub.branch_message_idx = sub_idx
                txn.writes[sub_key] = sub.as_dict()
                parent.children.append({"chat_id": sub_ref.get("chat_id", ""), "branch_message_idx": sub_idx})
        parent.children = [c for c in parent.children if c.get("chat_id") != child.chat_id]
        txn.writes[parent_key] = parent.as_dict()
        self._commit(txn)
        if released is not None:
            _record_released(released, self._project_slug(child_key), _tree_meta(child.as_dict()))
        return {"status": "ok"}

    def list_histories(self) -> dict[str, list[str]]:
        """Every chat outside a project, those with a leading `_` included."""
        return {"files": sorted(chat.history_file for chat in self._chat_files() if chat.slug is None)}

    def list_all(self) -> list[dict[str, Any]]:
        """Every chat of the user, project chats included, newest first."""
        chats = self._listed_chats()
        metas = self._metas(CHAT, _is_chat_key, require=("title",))
        tabs = self._project_tab_names({chat.slug for chat in chats if chat.slug})
        return [chat.listing(_stored_title(metas.get(chat.key)), tabs) for chat in chats]

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        """The chats whose question or answer text holds *query*, case-insensitive, newest first."""
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        chats = self._listed_chats()
        tabs = self._project_tab_names({chat.slug for chat in chats if chat.slug})
        hits: list[dict[str, Any]] = []
        for start in range(0, len(chats), _SEARCH_BATCH):
            batch = chats[start : start + _SEARCH_BATCH]
            bodies = self._docs.read_many(chat.key for chat in batch)
            for chat in batch:
                raw = bodies.get(chat.key)
                if not isinstance(raw, (dict, list)):
                    continue
                stored = Chat.from_raw(raw)
                matches = _search_messages(stored.messages, pattern)
                if matches:
                    title = stored.title if isinstance(stored.title, str) else None
                    hits.append({**chat.listing(title, tabs), "matches": matches})
                    if len(hits) >= limit:
                        return hits
        return hits

    def _listed_chats(self) -> list[_ListedChat]:
        """Every chat but those with a leading `_` or in a hidden folder, newest first. A chat without a known date comes last."""
        chats = [chat for chat in self._chat_files() if not PurePosixPath(chat.key).name.startswith("_")]
        chats.sort(key=lambda chat: chat.history_file)
        chats.sort(key=lambda chat: chat.modified.timestamp() if chat.modified else float("-inf"), reverse=True)
        return chats

    def _chat_files(self) -> list[_ListedChat]:
        """Every chat outside hidden folders, those with a leading `_` included."""
        prefix = f"{CHAT}/"
        entries = [e for e in self._docs.list(CHAT, recursive=True) if not e.is_dir]
        rels = [e.key.removeprefix(prefix) for e in entries]
        marker = f"/{PROJECT_JSON}"
        project_dirs = {rel.removesuffix(marker) for rel in rels if rel.count("/") == 1 and rel.endswith(marker)}
        chats: list[_ListedChat] = []
        for entry, rel in zip(entries, rels, strict=True):
            *dirs, name = rel.split("/")
            if _is_chat_file(name) and not _in_hidden_dir(dirs):
                chats.append(_ListedChat(entry.key, rel, dirs[0] if dirs and dirs[0] in project_dirs else None, entry.modified))
        return chats

    def _project_tab_names(self, slugs: set[str]) -> dict[str, dict[str, str]]:
        """Per project, the display name of each tab by its chat filename."""
        projects = self._docs.read_many(project_json(slug) for slug in sorted(slugs))
        names: dict[str, dict[str, str]] = {}
        for slug in slugs:
            data = projects.get(project_json(slug))
            tabs = data.get("tabs") if isinstance(data, dict) else None
            labels: dict[str, str] = {}
            for tab in tabs if isinstance(tabs, list) else []:
                label = (tab.get("name") or tab.get("title")) if isinstance(tab, dict) else None
                if isinstance(label, str) and label and isinstance(tab.get("filename"), str):
                    labels[tab["filename"]] = label
            names[slug] = labels
        return names

    def tree_metas(self) -> dict[str, Meta | None]:
        """The tree meta of every chat by storage key, None for an unreadable one."""
        return self._metas(CHAT, _is_chat_key)

    def _metas(
        self, prefix: str, select: Callable[[str], bool], *, require: Sequence[str] = ("refs", "uploads", "sandbox_assets")
    ) -> dict[str, Meta | None]:
        """Tree meta of the chats under *prefix* that *select* accepts, each with at least the fields *require*."""
        return self._docs.list_meta(prefix, select, _tree_meta, require=require)

    def get_branch_meta(self) -> dict[str, dict[str, Any]]:
        """Per listed chat its place in the branch tree, by file name. Children that no longer exist are left out.

        An unreadable chat has an empty entry.
        """
        metas = {self._rel(key): meta for key, meta in self._metas(CHAT, _is_chat_key).items()}
        metas_by_chat_id = {meta["chat_id"]: meta for meta in metas.values() if meta and meta["chat_id"]}
        return {
            filename: _branch_entry(meta, metas_by_chat_id) if meta else {}
            for filename, meta in sorted(metas.items())
            if _is_listed(filename)
        }

    def _descendants(self, txn: ChatTxn, chat: Chat) -> dict[str, Chat | None]:
        """Every stored descendant of *chat* by key, None for an unreadable one."""
        found: dict[str, Chat | None] = {}
        queue = list(chat.children)
        while queue:
            child_key = self._find(queue.pop(0).get("chat_id", ""))
            if not child_key or child_key in found or not self._docs.exists(child_key):
                continue
            child = found[child_key] = self._read_for(txn, child_key)
            if child:
                queue.extend(child.children)
        return found

    def _next_branch_filename(self, parent_key: str, parent_file: str) -> str:
        """The lowest free name of a branch beside its parent: `foo-00.json` for `foo.json`, `foo-00-00.json` for `foo-00.json`."""
        parent = PurePosixPath(parent_key)
        if "/" in parent_file:
            dir_prefix = parent_file.rsplit("/", 1)[0]
        elif parent.parent != PurePosixPath(CHAT):
            dir_prefix = parent.parent.name
        else:
            dir_prefix = None

        sibling_pattern = re.compile(r"^" + re.escape(parent.stem) + r"-(\d\d)$")
        names = (PurePosixPath(entry.key).name for entry in self._docs.list(str(parent.parent)))
        stems = (PurePosixPath(name).stem for name in names if name.endswith(".json"))
        existing_nums = {int(m.group(1)) for stem in stems if (m := sibling_pattern.match(stem))}
        next_num = 0
        while next_num in existing_nums:
            next_num += 1
        name = f"{parent.stem}-{next_num:02d}.json"
        return f"{dir_prefix}/{name}" if dir_prefix else name


def _has_parent_diverged(parent_qa_count: int | None, branch_message_idx: int | None) -> bool:
    """Whether a parent holds pairs past the one its child branched at, which refuses a merge. False when either is unknown."""
    if parent_qa_count is None or branch_message_idx is None:
        return False
    return parent_qa_count > branch_message_idx + 1


def _is_chat_file(name: str) -> bool:
    """Whether a file named *name* under the chat root is a chat, not the catalog or a project's state."""
    return PurePosixPath(name).suffix == ".json" and name not in (PROJECT_JSON, META_JSON)


def _is_chat_key(key: str) -> bool:
    return _is_chat_file(PurePosixPath(key).name)


def _is_listed(filename: str) -> bool:
    """Whether listings show the chat *filename*: neither it nor a folder on its path is hidden."""
    path = PurePosixPath(filename)
    return not path.name.startswith("_") and not _in_hidden_dir(path.parts[:-1])


def _branch_entry(meta: Meta, metas_by_chat_id: dict[str, Meta]) -> dict[str, Any]:
    parent = metas_by_chat_id.get(meta["parent_id"])
    return {
        "chat_id": meta["chat_id"],
        "parent_id": meta["parent_id"],
        "branch_message_idx": meta["branch_message_idx"],
        "children": [child for child in meta["children"] if child.get("chat_id") in metas_by_chat_id],
        "qa_count": meta["qa_count"],
        "has_parent_diverged": parent is not None and _has_parent_diverged(parent["qa_count"], meta["branch_message_idx"]),
    }


def _in_hidden_dir(dirs: Sequence[str]) -> bool:
    """Whether a folder on the path is private (`_` prefix) or the old memory system's."""
    return any(d.startswith("_") or d == MEMORY for d in dirs)


def _shared_message_count(parent: list[dict[str, Any]], child: list[dict[str, Any]]) -> int:
    """How many leading messages two histories have in common, whole pairs unless one history ends there."""
    shared = 0
    for ours, theirs in zip(parent, child, strict=False):
        if (ours.get("role"), ours.get("content")) != (theirs.get("role"), theirs.get("content")):
            break
        shared += 1
    is_one_a_prefix = shared in (len(parent), len(child))
    return shared if is_one_a_prefix else shared - shared % 2


def _attachments(messages: object) -> Iterator[dict[str, Any]]:
    for message in messages if isinstance(messages, list) else []:
        attachments = message.get("attachments") if isinstance(message, dict) else None
        yield from (item for item in (attachments if isinstance(attachments, list) else []) if isinstance(item, dict))


def _is_pdf(attachment: dict[str, Any]) -> bool:
    name = attachment.get("name")
    return attachment.get("mime") == "application/pdf" or (isinstance(name, str) and name.lower().endswith(".pdf"))


def _attachment_refs(messages: object) -> list[str]:
    """The files the attachments of *messages* refer to, and the library copy of each PDF."""
    refs: set[str] = set()
    for attachment in _attachments(messages):
        if isinstance(path := attachment.get("vaultPath"), str) and path:
            refs.add(path)
        name = attachment.get("name")
        # A PDF upload is copied into the library, and a missing reference falls back to that copy.
        if _is_pdf(attachment) and isinstance(name, str) and name and "/" not in name:
            refs.add(library_pdf(name))
    return sorted(refs)


# The storage key in the URL an uploaded attachment is shown from, whatever server address it was stored with.
_UPLOAD_URL = re.compile(r"/api/assets/(attachment/[^?#]+)")


def _shown_uploads(messages: object) -> list[str]:
    """The `upload_id` of every upload *messages* show, a bare file name where the attachment does not say whose upload it is."""
    shown: set[str] = set()
    for attachment in _attachments(messages):
        url = attachment.get("url")
        found = _UPLOAD_URL.search(url) if isinstance(url, str) else None
        upload = upload_id(unquote(found.group(1))) if found else None
        name = attachment.get("name")
        if upload is None and not attachment.get("vaultPath") and isinstance(name, str):
            upload = name
        if upload:
            shown.add(upload)
    return sorted(shown)


# Matches wherever a message names a sandbox file: in a tool call's outputs or a link in its text.
_SANDBOX_ASSET = re.compile(r"\bsandbox/assets/([0-9a-f]{64})\b")


def _shown_sandbox_assets(messages: object) -> list[str]:
    """The SHA-256 of every sandbox file *messages* name."""
    return sorted(set(_SANDBOX_ASSET.findall(json.dumps(messages))))


def _record_released(released: Released, slug: str | None, meta: Meta | None) -> None:
    """Record in *released* a deleted chat and what it used, nothing for an unreadable one."""
    if meta is None:
        return
    if isinstance(chat_id := meta["chat_id"], str) and chat_id:
        released.chat(chat_id, slug, meta["refs"], meta["uploads"])
    else:
        released.refs.update(meta["refs"])
        released.uploads.update(meta["uploads"])
    released.sandbox_assets.update(meta["sandbox_assets"])


def _tree_meta(raw: object) -> Meta | None:
    """A chat's place in the branch tree, title and used files, stored beside it. None when *raw* is no chat."""
    if not isinstance(raw, (dict, list)):
        return None
    chat = Chat.from_raw(raw)
    try:
        qa_count = chat.qa_count
    except (AttributeError, TypeError):
        # Malformed messages, but the chat's ID still counts.
        qa_count = None
    return {
        "chat_id": chat.chat_id,
        "parent_id": chat.parent_id,
        "branch_message_idx": chat.branch_message_idx,
        "children": chat.children,
        "qa_count": qa_count,
        "title": chat.title if isinstance(chat.title, str) else None,
        "refs": _attachment_refs(chat.messages),
        "uploads": _shown_uploads(chat.messages),
        "sandbox_assets": _shown_sandbox_assets(chat.messages),
    }


# Matches reported per chat.
SEARCH_MATCH_CAP = 20
# Characters a snippet shows on each side of its match.
SNIPPET_CONTEXT = 60
# Chats read at once while searching.
_SEARCH_BATCH = 50


@dataclass(frozen=True)
class _ListedChat:
    key: str
    history_file: str
    slug: str | None
    modified: datetime | None

    def listing(self, title: str | None, tab_names: dict[str, dict[str, str]]) -> dict[str, Any]:
        """The chat as the list and search routes return it, titled by its tab, else its own title, else its file name."""
        filename = self.history_file.removeprefix(f"{self.slug}/") if self.slug else self.history_file
        tab_name = tab_names.get(self.slug, {}).get(filename) if self.slug else None
        return {
            "historyFile": self.history_file,
            "projectSlug": self.slug,
            "title": tab_name or title or PurePosixPath(filename).stem,
            "updatedAt": self.modified.isoformat() if self.modified else "",
        }


def _stored_title(meta: Meta | None) -> str | None:
    title = meta.get("title") if meta else None
    return title if isinstance(title, str) and title else None


def _search_messages(messages: object, pattern: re.Pattern[str]) -> list[dict[str, Any]]:
    """Occurrences of *pattern* in each pair's question and answer, at most `SEARCH_MATCH_CAP`."""
    # Pairs as the frontend's `pairMessages` counts them, which takes `qaIndex`: a user message at an even index and the one after it.
    if not isinstance(messages, list):
        return []
    matches: list[dict[str, Any]] = []
    qa_index = 0
    for start in range(0, len(messages), 2):
        question = messages[start]
        if not isinstance(question, dict) or question.get("role") != "user":
            continue
        answer = messages[start + 1] if start + 1 < len(messages) else None
        for role, message in (("user", question), ("assistant", answer)):
            text = message.get("content") if isinstance(message, dict) else None
            if not isinstance(text, str):
                continue
            for ordinal, found in enumerate(pattern.finditer(text)):
                matches.append({"qaIndex": qa_index, "role": role, "ordinal": ordinal, "snippet": _snippet(text, found)})
                if len(matches) >= SEARCH_MATCH_CAP:
                    return matches
        qa_index += 1
    return matches


def _snippet(text: str, found: re.Match[str]) -> str:
    """The match with some text on each side, on one line."""
    start, end = max(0, found.start() - SNIPPET_CONTEXT), min(len(text), found.end() + SNIPPET_CONTEXT)
    snippet = " ".join(text[start:end].split())
    return f"{'…' if start > 0 else ''}{snippet}{'…' if end < len(text) else ''}"


def _build_payload(data: dict[str, Any] | None = None, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """The chat to store: the fields set in *data* over those set in *existing*, None being unset."""
    given = _set_fields(data)
    # A page that has not loaded the chat yet saves it without messages.
    if not given.get("messages"):
        given.pop("messages", None)
    return {"messages": [], **_set_fields(existing), **given}


def _set_fields(chat: dict[str, Any] | None) -> dict[str, Any]:
    if chat is None:
        return {}
    return {chat_field.name: value for chat_field in fields(Chat) if (value := chat.get(chat_field.name)) is not None}
