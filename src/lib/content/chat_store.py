"""Single seam for all chat-file I/O, validation, indexing, and cleanup.

- Every write and delete of a chat this store read is guarded by the revision it read, so none removes a turn another device
  stored meanwhile. The same holds for the `project.json` a delete rewrites, as `lib.content.project_store` writes it at the same time
- After a conflict an operation runs again on what is stored then. Only a save that names the revision its client read is
  refused, and pruning in a listing leaves the newer chat alone
- A save that names no revision still replaces the stored messages: its client asked for no check
- An unreadable chat file has no revision here, it is written and deleted unguarded
- A branch copies its parent's messages, so a chat can show uploads and sandbox files stored under another chat's ID
- Works with `lib.content.references`, which cleans up what a delete or merge records in `Released`
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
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
    from collections.abc import Callable, Collection, Iterator, Sequence
    from datetime import datetime

    from lib.content.references import Released


# Tries of a guarded read-modify-write before it gives up, one per concurrent writer (parallel uploads, chats on other devices).
GUARDED_ATTEMPTS = 10


class ParentDiverged(ValueError):
    """The parent chat gained pairs after the branch point, so a merge would interleave histories."""


@dataclass
class Chat:
    """A stored chat in its canonical fields. Legacy files hold a bare message list."""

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
        """Every canonical field, in the stored key order."""
        return dict(vars(self))

    @property
    def qa_count(self) -> int:
        """Number of user/assistant pairs: one per user message, answered or not."""
        return sum(m.get("role") == "user" for m in self.messages)


@dataclass
class ChatTxn:
    """The writes and deletes of one tree operation, committed together.

    - A key with an `expected` revision is guarded by it
    - `continued` holds the revision each moved chat had at its old key, so its count goes on at the new one
    """

    writes: dict[str, dict[str, Any]] = field(default_factory=dict)
    deletes: list[str] = field(default_factory=list)
    expected: dict[str, Revision] = field(default_factory=dict)
    continued: dict[str, Revision] = field(default_factory=dict)


class ChatStore:
    """Owns all chat-file reads, writes, deletes, branching, merging, and indexing."""

    def __init__(self, *, data_store: DataStore) -> None:
        self._docs = JsonDocs(data_store)
        self._chat_id_index: dict[str, str] | None = None

    @property
    def docs(self) -> JsonDocs:
        """The documents this store reads and writes, shared with the project catalog."""
        return self._docs

    @staticmethod
    def _key(filename: str) -> str:
        """Storage key of *filename* under the chat root, rejecting traversal."""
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
        """The chat at *key* and the revision that guards its rewrite: `ABSENT` when missing, (None, None) when unreadable."""
        try:
            raw, revision = self._docs.read_with_revision(key)
        except StorageNotFoundError:
            return None, ABSENT
        except ValueError:
            return None, None
        return Chat.from_raw(raw), revision

    def _read_for(self, txn: ChatTxn, key: str) -> Chat | None:
        """The chat at *key*, None when it is missing or unreadable. What *txn* does to it is guarded by the revision read."""
        chat, revision = self._read(key)
        if revision is not None:
            txn.expected[key] = revision
        return chat

    def _find(self, chat_id: str) -> str | None:
        """Key of the chat with this ID, building the index on first use."""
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
        """Keep a built index in step with committed writes and deletes instead of rebuilding it."""
        if self._chat_id_index is None:
            return
        touched = set(deletes) | set(writes)
        self._chat_id_index = {chat_id: key for chat_id, key in self._chat_id_index.items() if key not in touched}
        for key, data in writes.items():
            if key not in deletes and data.get("chat_id") and _is_chat_key(key):
                self._chat_id_index[data["chat_id"]] = key

    def _commit(self, txn: ChatTxn) -> None:
        """Apply a tree operation in one transaction. Raises StorageConflictError when a guarded write or delete is stale."""
        meta = {key: m for key, data in txn.writes.items() if _is_chat_key(key) and (m := _tree_meta(data)) is not None}
        self._docs.apply(txn.writes.items(), txn.deletes, meta=meta, expected=txn.expected, continued=txn.continued)
        self._reindex(txn.writes, txn.deletes)

    def _on_stored_chats[T](self, operation: Callable[[], T]) -> T:
        """Run the guarded read-modify-write *operation*, again from its reads after each conflict with another writer."""
        for _ in range(GUARDED_ATTEMPTS):
            try:
                return operation()
            except StorageConflictError:
                # The other writer may have moved or deleted a chat
                self.invalidate_index()
        raise StorageConflictError("The chat or its project kept changing on another device; try again")

    def load(self, filename: str) -> dict[str, Any] | None:
        """Load a chat file and its revision in one read. Returns None on failure."""
        key = self._key(filename)
        try:
            raw, revision = self._docs.read_with_revision(key)
        except Exception:
            return None
        return {**Chat.from_raw(raw).as_dict(), "revision": revision.token}

    def save(self, filename: str, data: dict[str, Any] | None = None) -> dict[str, str]:
        """Write a chat file, merging *data* over the stored chat. A file that holds another chat raises ValueError.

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
        """Merge *data* over the chat stored right now, which must have the revision *expected* when given."""
        existing, stored_revision = self._read(key)
        if existing and existing.chat_id and data and data.get("chat_id") and existing.chat_id != data["chat_id"]:
            raise ValueError("Chat ID mismatch")
        if expected is not None and expected != stored_revision:
            raise StorageConflictError(f"{key} changed on another device; reload before saving")
        payload = _build_payload(data, existing.as_dict() if existing else None)
        meta = _tree_meta(payload) if _is_chat_key(key) else None
        revision = self._docs.write(key, payload, expected=stored_revision, meta=meta)
        self._reindex({key: payload}, [])
        return revision

    def delete(self, filename: str, *, released: Released | None = None) -> dict[str, str]:
        """Delete a single chat file. Updates parent children array and project tab registry if applicable."""
        key = self._key(filename)
        if not self._docs.exists(key):
            raise FileNotFoundError(filename)
        if self._docs.is_dir(key):
            # A folder holds no chat of its own: it goes with everything under it.
            if released is not None:
                self.release_chats_under(key, self._project_slug(f"{key}/_"), released)
            self._docs.delete(key, recursive=True)
            self.invalidate_index()
        self._delete_nodes(lambda txn: {key: self._read_for(txn, key)}, released)
        return {"status": "ok"}

    def cascade_delete(self, filename: str, *, released: Released | None = None) -> dict[str, Any]:
        """Delete a root conversation and all its descendants."""
        root = self._key(filename)
        if not self._docs.exists(root):
            raise FileNotFoundError(filename)

        def conversation(txn: ChatTxn) -> dict[str, Chat | None]:
            chat = self._read_for(txn, root)
            return {root: chat, **(self._descendants(txn, chat) if chat else {})}

        deleted = self._delete_nodes(conversation, released)
        return {"status": "ok", "deleted": [self._rel(key) for key in deleted]}

    def release_chats_under(self, directory: str, slug: str | None, released: Released) -> None:
        """Record every chat stored under the storage key *directory* in *released*, read from meta, before it is deleted."""
        for meta in self._metas(directory, _is_chat_key).values():
            _record_released(released, slug, meta)

    def _delete_nodes(self, read_nodes: Callable[[ChatTxn], dict[str, Chat | None]], released: Released | None) -> list[str]:
        """Delete the chats *read_nodes* reads for the transaction it is given, as they are stored then, and answer their keys.

        - They are detached from parents and project tabs in the same commit, and recorded in *released*
        - Their uploads and derived data are cleaned up by the caller after this commit, never before
        """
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
        """Stage the deletion of *nodes*, with the parents and project tabs as stored right now."""
        txn.deletes = [key for key in nodes if txn.expected.get(key) != ABSENT]
        for key, chat in nodes.items():
            if chat and chat.chat_id:
                parent_key = self._find(chat.parent_id) if chat.parent_id else None
                # A parent that is deleted too needs no update.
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
        """Drop the tab of *filename*, guarded by the revision read here. An unreadable `project.json` stays as it is."""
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

    def _prune_children_list(self, children: list[dict[str, Any]], known_chat_ids: Collection[str]) -> list[dict[str, Any]]:
        """Drop children whose files are gone. *known_chat_ids* were just read, so they skip the lookup."""
        pruned: list[dict[str, Any]] = []
        for child in children:
            chat_id = child.get("chat_id", "")
            if not chat_id:
                continue
            if chat_id in known_chat_ids:
                pruned.append(child)
                continue
            child_key = self._find(chat_id)
            if child_key and self._docs.exists(child_key):
                pruned.append(child)
        return pruned

    def move(self, filename: str, target_dir: str) -> dict[str, Any]:
        """Move a chat into project *target_dir* (empty for root) with a root chat's descendants. Name clashes get a numeric suffix.

        `new_paths` holds the new path of every chat that moved by its old one.
        """
        return self._on_stored_chats(lambda: self._move(filename, target_dir))

    def _move(self, filename: str, target_dir: str) -> dict[str, Any]:
        src = self._key(filename)
        if not self._docs.exists(src):
            raise FileNotFoundError(filename)
        txn = ChatTxn()
        chat = self._read_for(txn, src)
        if target_dir and not self._docs.exists(f"{self._key(target_dir)}/{PROJECT_JSON}"):
            raise ValueError(f"'{target_dir}' is not a project")
        dst_dir = self._key(target_dir) if target_dir else CHAT
        new_paths: dict[str, str] = {}

        if chat and chat.parent_id is None and chat.children:
            for child_key, child in self._descendants(txn, chat).items():
                # A descendant already in the target directory is rewritten in place.
                if f"{dst_dir}/{PurePosixPath(child_key).name}" == child_key:
                    txn.writes[child_key] = _build_payload(child.as_dict() if child else None)
                else:
                    new_paths[self._rel(child_key)] = self._rel(self._stage_move(txn, child_key, child, dst_dir))

        new_path = self._rel(self._stage_move(txn, src, chat, dst_dir))
        new_paths[self._rel(src)] = new_path
        self._commit(txn)
        return {"status": "ok", "new_path": new_path, "new_paths": new_paths}

    def _stage_move(self, txn: ChatTxn, source: str, chat: Chat | None, directory: str) -> str:
        """Move *chat*, read for *txn* at *source*, to a free key in *directory* and answer that key."""
        target = self._free_key(txn, directory, PurePosixPath(source).name)
        self._stage_new(txn, target, _build_payload(chat.as_dict() if chat else None))
        if source in txn.expected:
            txn.continued[target] = txn.expected[source]
        txn.deletes.append(source)
        return target

    @staticmethod
    def _stage_new(txn: ChatTxn, key: str, data: dict[str, Any]) -> None:
        """Write *data* to the free *key*: a chat stored there meanwhile is a conflict, never replaced."""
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
        """Copy history through pair *branch_message_idx* into a new child chat and link it from the parent."""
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
        # Keep pairs 0..idx inclusive, two messages each.
        cutoff = min(branch_message_idx * 2 + 2, len(parent.messages))
        child_chat_id = uuid.uuid4().hex[:12]
        child_filename = self._next_branch_filename(parent_key, parent_file)
        child_key = self._key(child_filename)
        parent.children.append({"chat_id": child_chat_id, "branch_message_idx": branch_message_idx})
        child: dict[str, Any] = {
            "messages": parent.messages[:cutoff],
            "parent_id": parent.chat_id,
            "branch_message_idx": branch_message_idx,
            "children": [],
        }
        if parent.chat_id:
            child["chat_id"] = child_chat_id
        if parent.title:
            child["title"] = parent.title
        # Branching has always stored an explicit row for the child's folder.
        self._docs.mkdir(str(PurePosixPath(child_key).parent))
        txn.writes[parent_key] = parent.as_dict()
        self._stage_new(txn, child_key, child)
        self._commit(txn)
        return {"status": "ok", "child_file": child_filename, "chat_id": child_chat_id}

    def merge(self, child_file: str, *, released: Released | None = None) -> dict[str, Any]:
        """Fold a child branch back into its parent, re-parent its own children, and delete it.

        - The parent keeps its messages and gains the child's from where the two histories differ
        - A pair at the branch point that was asked again in the child stands behind the parent's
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
        """List every chat outside a project, `_` files included: a history is simply a chat with no project."""
        return {"files": sorted(chat.history_file for chat in self._chat_files() if chat.slug is None)}

    def list_all(self) -> list[dict[str, Any]]:
        """Every chat of the user, project chats included, newest first, without reading chat bodies."""
        chats = self._listed_chats()
        # Meta written before titles were stored is derived once from the chat body and kept.
        metas = self._metas(CHAT, _is_chat_key, require=("title",))
        tabs = self._project_tab_names({chat.slug for chat in chats if chat.slug})
        return [chat.listing(_stored_title(metas.get(chat.key)), tabs) for chat in chats]

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Chats whose question or answer text holds *query* (case-insensitive), newest first, at most *limit* of them.

        Nothing is indexed: chat bodies are read in batches, newest first, until *limit* chats matched.
        """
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
        """Every listed chat (hidden folders and `_` files left out), newest first, from one listing query."""
        chats = [chat for chat in self._chat_files() if not PurePosixPath(chat.key).name.startswith("_")]
        # Newest first, a chat without a known date last, the path breaking ties so the order is stable.
        chats.sort(key=lambda chat: chat.history_file)
        chats.sort(key=lambda chat: chat.modified.timestamp() if chat.modified else float("-inf"), reverse=True)
        return chats

    def _chat_files(self) -> list[_ListedChat]:
        """Every chat outside hidden folders, `_` files included, from one listing query."""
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
        """Per project, the display name of each tab by its chat filename, as the sidebar labels project chats."""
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
        """Stored tree meta of every chat, what its messages use included (`_tree_meta`), without reading chat bodies."""
        return self._metas(CHAT, _is_chat_key)

    def _metas(
        self, prefix: str, select: Callable[[str], bool], *, require: Sequence[str] = ("refs", "uploads", "sandbox_assets")
    ) -> dict[str, Meta | None]:
        """Tree meta of the chats under *prefix* that *select* accepts. Meta stored without a field of *require* is derived again."""
        return self._docs.list_meta(prefix, select, _tree_meta, require=require)

    def get_branch_meta(self) -> dict[str, dict[str, Any]]:
        """Per-chat tree metadata keyed by path. Prunes dead children from chat files as a side effect."""
        # One query for the metadata stored beside each chat, no chat bodies. Chat IDs read here vouch
        # for their own existence, so pruning only falls back to the full index for genuinely missing children.
        root_prefix = f"{CHAT}/"

        def listed(key: str) -> bool:
            rel = PurePosixPath(key.removeprefix(root_prefix))
            return _is_chat_file(rel.name) and not rel.name.startswith("_") and not _in_hidden_dir(rel.parts[:-1])

        metas = self._metas(CHAT, listed)
        by_chat_id = {meta["chat_id"]: meta for meta in metas.values() if meta and meta["chat_id"]}
        return {
            str(PurePosixPath(key.removeprefix(root_prefix))): self._extract_meta(key, metas[key], by_chat_id)
            for key in sorted(metas)
        }

    def _extract_meta(self, key: str, meta: Meta | None, metas_by_chat_id: dict[str, Meta]) -> dict[str, Any]:
        if meta is None:
            return {}
        known_chat_ids = metas_by_chat_id.keys()
        parent = metas_by_chat_id.get(meta["parent_id"])
        children = self._prune_children_list(meta["children"], known_chat_ids)
        if children != meta["children"]:
            chat, revision = self._read(key)
            if chat is not None:
                chat.children = self._prune_children_list(chat.children, known_chat_ids)
                payload = chat.as_dict()
                # A chat that changed meanwhile stays as it is, a later listing prunes it
                with suppress(StorageConflictError):
                    self._docs.write(key, payload, expected=revision, meta=_tree_meta(payload))
        return {
            "chat_id": meta["chat_id"],
            "parent_id": meta["parent_id"],
            "branch_message_idx": meta["branch_message_idx"],
            "children": children,
            "qa_count": meta["qa_count"],
            "has_parent_diverged": parent is not None and _has_parent_diverged(parent["qa_count"], meta["branch_message_idx"]),
        }

    def _descendants(self, txn: ChatTxn, chat: Chat) -> dict[str, Chat | None]:
        """Every stored descendant of *chat*, breadth first, read for *txn* (None when unreadable)."""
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
        """Pick the next free `<parent stem>-NN.json` name beside the parent, keeping its directory prefix."""
        parent = PurePosixPath(parent_key)
        if "/" in parent_file:
            dir_prefix = parent_file.rsplit("/", 1)[0]
        elif parent.parent != PurePosixPath(CHAT):
            dir_prefix = parent.parent.name
        else:
            dir_prefix = None

        # Root `foo.json` -> `foo-00.json`, child `foo-00.json` -> `foo-00-00.json`. Lowest free number wins.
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
    """Whether a file named *name* in the chat namespace is a chat (not the catalog or a project's state)."""
    return PurePosixPath(name).suffix == ".json" and name not in (PROJECT_JSON, META_JSON)


def _is_chat_key(key: str) -> bool:
    """Whether the file at storage *key* is a chat."""
    return _is_chat_file(PurePosixPath(key).name)


def _in_hidden_dir(dirs: Sequence[str]) -> bool:
    """Whether a folder on the path is private (`_` prefix) or the old memory system's, both left out of chat listings."""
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
    """What the attachments of *messages* reference: each `vaultPath`, and the library copy `PDFs/<name>` of a PDF."""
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
    """The `upload_id` of every upload *messages* show.

    An attachment whose URL names no upload, and that is no live reference, counts by its bare file name: it could be
    any chat's upload of that name.
    """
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


# The storage key of a sandbox file, wherever a message names it: a tool call's outputs or a link in its text.
_SANDBOX_ASSET = re.compile(r"\bsandbox/assets/([0-9a-f]{64})\b")


def _shown_sandbox_assets(messages: object) -> list[str]:
    """The SHA-256 of every sandbox file *messages* name."""
    return sorted(set(_SANDBOX_ASSET.findall(json.dumps(messages))))


def _record_released(released: Released, slug: str | None, meta: Meta | None) -> None:
    """Record a deleted chat and what it used, from its tree *meta*, in *released*. An unreadable chat has none."""
    if meta is None:
        return
    if isinstance(chat_id := meta["chat_id"], str) and chat_id:
        released.chat(chat_id, slug, meta["refs"], meta["uploads"])
    else:
        released.refs.update(meta["refs"])
        released.uploads.update(meta["uploads"])
    released.sandbox_assets.update(meta["sandbox_assets"])


def _tree_meta(raw: object) -> Meta | None:
    """Tree fields, title and what the messages of a parsed chat use, stored beside it. None when *raw* is no chat."""
    if not isinstance(raw, (dict, list)):
        return None
    chat = Chat.from_raw(raw)
    try:
        qa_count = chat.qa_count
    except (AttributeError, TypeError):
        # Malformed messages: the chat still counts for the ID index, it just has no pair count.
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


# Matches reported per chat, and the characters a snippet shows on each side of its match.
SEARCH_MATCH_CAP = 20
SNIPPET_CONTEXT = 60
# Chat bodies read per query while searching, so a search that fills its limit early reads no more.
_SEARCH_BATCH = 50


@dataclass(frozen=True)
class _ListedChat:
    """A chat found by a listing: storage key, history file, project slug and last write."""

    key: str
    history_file: str
    slug: str | None
    modified: datetime | None

    def listing(self, title: str | None, tab_names: dict[str, dict[str, str]]) -> dict[str, Any]:
        """The chat as the list and search routes answer it. Titled like the sidebar: tab name, chat title, file stem."""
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
    """Occurrences of *pattern* in each pair's question and answer, at most `SEARCH_MATCH_CAP`.

    Pairs as the frontend's `pairMessages` builds them: a user message at an even index and the message after it,
    so `qaIndex` is the pair's position and the one `ChatFocus` takes.
    """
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
    """The match with up to `SNIPPET_CONTEXT` characters on each side, whitespace folded to one line."""
    start, end = max(0, found.start() - SNIPPET_CONTEXT), min(len(text), found.end() + SNIPPET_CONTEXT)
    snippet = " ".join(text[start:end].split())
    return f"{'…' if start > 0 else ''}{snippet}{'…' if end < len(text) else ''}"


def _build_payload(data: dict[str, Any] | None = None, existing: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge chat fields, preferring *data*, then *existing*."""
    data = data or {}
    existing = existing or {}
    if data.get("messages"):
        messages = data["messages"]
    elif existing.get("messages") is not None:
        messages = existing["messages"]
    else:
        messages = data.get("messages", [])
    payload: dict[str, Any] = {"messages": messages}

    # Falsy values never win: the first truthy of data, existing is kept.
    for key in ("chat_id", "title", "usage"):
        value = data.get(key) or existing.get(key)
        if value:
            payload[key] = value

    # Only None is "unset" here, so a falsy value in data still replaces the stored one.
    for key in ("parent_id", "branch_message_idx", "children"):
        if data.get(key) is not None:
            payload[key] = data[key]
        elif key in existing:
            payload[key] = existing[key]

    return payload
