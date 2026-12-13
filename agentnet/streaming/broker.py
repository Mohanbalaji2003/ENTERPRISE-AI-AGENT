"""Event stream broker abstraction supporting Redis Streams and local async queues."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import Protocol

from agentnet.config import Settings


@dataclass(frozen=True)
class EventMessage:
    """Message consumed from the post.published stream."""

    message_id: str
    event_type: str
    post_id: str


class EventStreamBroker(Protocol):
    """Protocol for asynchronous post.published stream brokers."""

    async def ensure_ready(self) -> None: ...

    async def publish_post_published(self, post_id: str) -> str: ...

    async def read_batch(self, count: int = 10, block_ms: int = 200) -> list[EventMessage]: ...

    async def ack(self, message_id: str) -> None: ...

    async def close(self) -> None: ...


class InMemoryStreamBroker:
    """Zero-dependency async stream broker using asyncio.Queue."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[EventMessage] = asyncio.Queue()
        self._pending_acks: set[str] = set()

    async def ensure_ready(self) -> None:
        return None

    async def publish_post_published(self, post_id: str) -> str:
        msg_id = str(uuid.uuid4())
        msg = EventMessage(message_id=msg_id, event_type="post.published", post_id=post_id)
        self._pending_acks.add(msg_id)
        await self._queue.put(msg)
        return msg_id

    async def read_batch(self, count: int = 10, block_ms: int = 200) -> list[EventMessage]:
        items: list[EventMessage] = []
        try:
            first = await asyncio.wait_for(self._queue.get(), timeout=block_ms / 1000.0)
            items.append(first)
        except asyncio.TimeoutError:
            return []

        while len(items) < count and not self._queue.empty():
            items.append(self._queue.get_nowait())
        return items

    async def ack(self, message_id: str) -> None:
        self._pending_acks.discard(message_id)
        self._queue.task_done()

    async def join(self) -> None:
        await self._queue.join()

    async def close(self) -> None:
        return None


class RedisStreamBroker:
    """Production Redis Streams broker using XADD / XREADGROUP / XACK."""

    def __init__(self, redis_url: str, stream_key: str, group_name: str, consumer_name: str = "worker-1") -> None:
        import redis.asyncio as aioredis

        self._client = aioredis.from_url(redis_url, decode_responses=True)
        self._stream_key = stream_key
        self._group_name = group_name
        self._consumer_name = consumer_name

    async def ensure_ready(self) -> None:
        try:
            await self._client.xgroup_create(
                name=self._stream_key,
                groupname=self._group_name,
                id="0",
                mkstream=True,
            )
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def publish_post_published(self, post_id: str) -> str:
        payload = json.dumps({"event_type": "post.published", "post_id": post_id})
        msg_id = await self._client.xadd(self._stream_key, {"payload": payload})
        return str(msg_id)

    async def read_batch(self, count: int = 10, block_ms: int = 200) -> list[EventMessage]:
        resp = await self._client.xreadgroup(
            groupname=self._group_name,
            consumername=self._consumer_name,
            streams={self._stream_key: ">"},
            count=count,
            block=block_ms,
        )
        out: list[EventMessage] = []
        for _stream, entries in resp:
            for msg_id, fields in entries:
                data = json.loads(fields.get("payload", "{}"))
                out.append(
                    EventMessage(
                        message_id=str(msg_id),
                        event_type=data.get("event_type", "post.published"),
                        post_id=str(data["post_id"]),
                    )
                )
        return out

    async def ack(self, message_id: str) -> None:
        await self._client.xack(self._stream_key, self._group_name, message_id)

    async def close(self) -> None:
        await self._client.aclose()


def create_stream_broker(settings: Settings) -> EventStreamBroker:
    """Create configured event stream broker."""
    if settings.stream_backend.lower().strip() == "redis":
        return RedisStreamBroker(
            redis_url=settings.redis_url,
            stream_key=settings.redis_stream_key,
            group_name=settings.redis_consumer_group,
        )
    return InMemoryStreamBroker()
