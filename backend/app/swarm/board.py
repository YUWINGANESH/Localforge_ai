"""Persistent SQLite-backed swarm message board with event-driven wakeup."""
from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.database.sqlite_store import SQLiteStore

MENTION_RE = re.compile(r"@([a-zA-Z0-9][a-zA-Z0-9_-]*)")
SEQ_REF_RE = re.compile(r"#(\d+)\b")


@dataclass
class BoardMessage:
    """Single message posted on a swarm's shared message board."""

    id: str
    swarm_id: str
    seq: int
    sender: str
    mentions: list[str]
    refs: list[int]
    reply_to_seq: int | None
    content: str
    is_done: bool
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "swarm_id": self.swarm_id,
            "seq": self.seq,
            "sender": self.sender,
            "mentions": self.mentions,
            "refs": self.refs,
            "reply_to_seq": self.reply_to_seq,
            "content": self.content,
            "is_done": self.is_done,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoardMessage:
        return cls(
            id=str(data["id"]),
            swarm_id=str(data["swarm_id"]),
            seq=int(data["seq"]),
            sender=str(data["sender"]),
            mentions=list(data.get("mentions") or []),
            refs=[int(r) for r in (data.get("refs") or [])],
            reply_to_seq=data.get("reply_to_seq"),
            content=str(data["content"]),
            is_done=bool(data.get("is_done")),
            created_at=str(data["created_at"]),
        )


def parse_mentions(content: str) -> list[str]:
    seen: list[str] = []
    for match in MENTION_RE.findall(content or ""):
        name = match.lower()
        if name not in seen:
            seen.append(name)
    return seen


def parse_refs(content: str) -> list[int]:
    seen: list[int] = []
    for match in SEQ_REF_RE.findall(content or ""):
        num = int(match)
        if num not in seen:
            seen.append(num)
    return seen


def has_incomplete_marker(content: str, sender: str = "") -> bool:
    if sender.strip().lower() == "coordinator":
        return False
    lower = (content or "").lower()
    return "[incomplete" in lower or "[error]" in lower


def has_done_marker(content: str, sender: str = "") -> bool:
    if sender.strip().lower() == "coordinator":
        return False
    if has_incomplete_marker(content, sender=sender):
        return False
    return "[done]" in (content or "").lower()


class SwarmBoard:
    """Persistent message board with atomic seq ordering and asyncio.Condition wakeups."""

    def __init__(self, store: SQLiteStore):
        self.store = store
        self._conditions: dict[str, asyncio.Condition] = {}
        self._listeners: dict[str, list[Callable[[BoardMessage], Awaitable[None]]]] = {}

    def _get_condition(self, swarm_id: str) -> asyncio.Condition:
        cond = self._conditions.get(swarm_id)
        if cond is None:
            cond = asyncio.Condition()
            self._conditions[swarm_id] = cond
        return cond

    def add_listener(self, swarm_id: str, callback: Callable[[BoardMessage], Awaitable[None]]) -> None:
        self._listeners.setdefault(swarm_id, []).append(callback)

    def remove_listeners(self, swarm_id: str) -> None:
        self._listeners.pop(swarm_id, None)
        self._conditions.pop(swarm_id, None)

    async def post_message(
        self,
        swarm_id: str,
        sender: str,
        content: str,
        *,
        reply_to_seq: int | None = None,
    ) -> BoardMessage:
        """Persist a new message and wake any sleeping swarm agents."""
        mentions = parse_mentions(content)
        refs = parse_refs(content)
        is_done = has_done_marker(content, sender=sender)

        raw = self.store.append_swarm_board_message(
            msg_id=str(uuid.uuid4()),
            swarm_id=swarm_id,
            sender=sender,
            mentions=mentions,
            refs=refs,
            content=content,
            reply_to_seq=reply_to_seq,
            is_done=is_done,
        )
        msg = BoardMessage.from_dict(raw)

        cond = self._get_condition(swarm_id)
        async with cond:
            cond.notify_all()

        for cb in list(self._listeners.get(swarm_id, [])):
            try:
                await cb(msg)
            except Exception:
                pass

        return msg

    def read_board(self, swarm_id: str, since_seq: int = 0, limit: int = 200) -> list[BoardMessage]:
        """Read persisted board messages starting after `since_seq`."""
        rows = self.store.read_swarm_board(swarm_id, since_seq=since_seq, limit=limit)
        return [BoardMessage.from_dict(r) for r in rows]

    @staticmethod
    def _matches(
        msg: BoardMessage,
        *,
        for_recipient: str | None,
        require_done: bool,
        ignore_sender: str | None,
        wake_on_incomplete: bool = False,
    ) -> bool:
        if ignore_sender and msg.sender == ignore_sender:
            return False
        is_terminal_incomplete = wake_on_incomplete and has_incomplete_marker(msg.content, sender=msg.sender)
        if require_done and not (msg.is_done or is_terminal_incomplete):
            return False
        if for_recipient:
            target = for_recipient.lower()
            if target in msg.mentions or "all" in msg.mentions:
                return True
            # When waiting for [done] as coordinator, accept any [done] or terminal [incomplete]/[error] post too
            if require_done and (msg.is_done or is_terminal_incomplete):
                return True
            return False
        return True

    async def wait_for_messages(
        self,
        swarm_id: str,
        *,
        since_seq: int = 0,
        for_recipient: str | None = None,
        ignore_sender: str | None = None,
        require_done: bool = False,
        wake_on_incomplete: bool = False,
        timeout: float = 60.0,
        cancel_event: asyncio.Event | None = None,
    ) -> list[BoardMessage]:
        """Sleep on an asyncio.Condition until matching messages arrive or timeout/cancel."""
        deadline = time.monotonic() + max(0.05, timeout)
        cond = self._get_condition(swarm_id)

        async def _cancel_notifier() -> None:
            if cancel_event is None:
                return
            await cancel_event.wait()
            async with cond:
                cond.notify_all()

        cancel_task = asyncio.create_task(_cancel_notifier()) if cancel_event is not None else None
        try:
            async with cond:
                while True:
                    existing = self.read_board(swarm_id, since_seq=since_seq)
                    matched = [
                        m
                        for m in existing
                        if self._matches(
                            m,
                            for_recipient=for_recipient,
                            require_done=require_done,
                            ignore_sender=ignore_sender,
                            wake_on_incomplete=wake_on_incomplete,
                        )
                    ]
                    if matched:
                        return matched
                    if cancel_event and cancel_event.is_set():
                        return []
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return []
                    try:
                        await asyncio.wait_for(cond.wait(), timeout=remaining)
                    except TimeoutError:
                        return []
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                try:
                    await cancel_task
                except asyncio.CancelledError:
                    pass
