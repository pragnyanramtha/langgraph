"""Shared-stream fan-out controller for the v3 thread streaming protocol.

`StreamController` owns the shared SSE handle, subscription registry, dedup
set, and background fan-out task. `AsyncThreadStream` holds one controller
and delegates all shared-stream operations to it.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_protocol import Event, SubscribeParams

from langgraph_sdk.stream.transport import EventStreamHandle, ProtocolSseTransport


@dataclass
class _Subscription:
    """Internal record for one active subscription on a `StreamController`."""

    id: int
    params: SubscribeParams
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    # Why: asyncio.Queue[Event | None] as a subscript in the field annotation
    # causes a type error with ty; bare asyncio.Queue is accepted.


async def _close_after(handle: EventStreamHandle, *, delay: float = 0.0) -> None:
    """Close a handle, optionally after a brief delay.

    Used to detach closing the old stream from the synchronous rotation step
    so the new stream can absorb server-side replayed events first.
    """
    if delay:
        await asyncio.sleep(delay)
    await handle.close()


class StreamController:
    """Owns the shared SSE handle, subscription registry, and fan-out task.

    Constructed by `AsyncThreadStream.__aenter__` with the session transport
    and a `run_start_gate` callable. All shared-stream operations on
    `AsyncThreadStream` delegate here.

    Args:
        transport: the `ProtocolSseTransport` bound to this thread session.
        run_start_gate: zero-argument async callable that resolves once the
            current `run.start` has committed server-side (no-op when no
            run is in flight).
    """

    def __init__(
        self,
        transport: ProtocolSseTransport,
        run_start_gate: Callable[[], Awaitable[None]],
        *,
        max_reconnect_attempts: int = 5,
    ) -> None:
        self._transport = transport
        self._run_start_gate = run_start_gate
        self._next_subscription_id = 1
        self._subscriptions: dict[int, _Subscription] = {}
        self._seen_event_ids: set[str] = set()
        self._shared_stream: EventStreamHandle | None = None
        self._shared_stream_filter: dict[str, Any] | None = None
        self._fanout_task: asyncio.Task[None] | None = None
        self._closed = False
        self._cursor: int | None = None
        self._max_reconnect_attempts = max_reconnect_attempts

    # ------------------------------------------------------------------
    # Subscription registry
    # ------------------------------------------------------------------

    def register_subscription(self, params: SubscribeParams) -> _Subscription:
        """Allocate a subscription id and add it to the registry."""
        sub = _Subscription(id=self._next_subscription_id, params=params)
        self._next_subscription_id += 1
        self._subscriptions[sub.id] = sub
        return sub

    def unregister_subscription(self, subscription_id: int) -> None:
        """Remove a subscription from the registry. No-op if already absent."""
        self._subscriptions.pop(subscription_id, None)

    # ------------------------------------------------------------------
    # Fan-out task management
    # ------------------------------------------------------------------

    def ensure_fanout_running(self) -> None:
        """Start the fan-out task if it is not already running."""
        if self._fanout_task is None or self._fanout_task.done():
            self._fanout_task = asyncio.create_task(self._fanout())

    async def _fanout(self) -> None:
        """Single consumer of the shared SSE; routes events to subscriptions.

        Why: rotation in `reconcile_stream` replaces `_shared_stream` mid-loop.
        Re-read `self._shared_stream` on each outer iteration so we always
        consume from the current handle. The old handle's iterator exhausts
        naturally after `_close_after` closes it.

        On a post-ready transport drop (non-cancelled error in `shared.done`),
        attempts to reconnect up to `_max_reconnect_attempts` times before
        giving up and closing subscriber queues.
        """
        from langgraph_sdk.stream.subscription import matches_subscription

        while not self._closed:
            shared = self._shared_stream
            if shared is None:
                return
            try:
                async for event in self._dedup_iter(shared.events):
                    if self._closed:
                        break
                    for sub in list(self._subscriptions.values()):
                        if matches_subscription(event, sub.params):
                            sub.queue.put_nowait(event)
            except Exception:
                pass  # transport drop — check shared.done below

            if self._shared_stream is shared:
                err = await shared.done
                if (
                    err is not None
                    and not isinstance(err, asyncio.CancelledError)
                    and not self._closed
                ):
                    reconnected = await self._reconnect_shared_stream()
                    if reconnected:
                        continue
                break
            # Rotation: loop again to pick up the new _shared_stream.

        # Terminate consumers cleanly on shutdown / stream-end.
        for sub in self._subscriptions.values():
            sub.queue.put_nowait(None)

    async def _reconnect_shared_stream(self) -> bool:
        """Attempt to reopen the shared stream after a transport drop.

        Returns True if a new stream was successfully opened, False if all
        reconnect attempts were exhausted or the controller was closed.
        """
        base_filter = self._shared_stream_filter
        if base_filter is None:
            return False
        last_err: BaseException | None = None
        for _ in range(self._max_reconnect_attempts):
            if self._closed:
                return False
            try:
                new_stream = self._transport.open_event_stream(
                    self._filter_with_since(base_filter)
                )
                await new_stream.ready
            except BaseException as exc:
                last_err = exc
                await asyncio.sleep(0.05)
                continue
            self._shared_stream = new_stream
            return True
        if last_err is not None:
            for sub in self._subscriptions.values():
                sub.queue.put_nowait(None)
        return False

    # ------------------------------------------------------------------
    # Stream reconciliation
    # ------------------------------------------------------------------

    async def reconcile_stream(self, candidate_filter: SubscribeParams) -> None:
        """Ensure the shared SSE covers `candidate_filter`. Rotate if not.

        Open-new-before-close-old: any events buffered server-side between
        the two opens are replayed on the new SSE, and the per-thread
        `_seen_event_ids` set dedupes the overlap. Awaits `new_stream.ready`
        so the HTTP connection is established before returning, guaranteeing
        that both old and new streams are simultaneously connected during
        rotation (enabling correct peak-count tracking and dedup correctness).
        """
        await self._run_start_gate()
        from langgraph_sdk.stream.subscription import filter_covers

        if (
            self._shared_stream is not None
            and self._shared_stream_filter is not None
            and filter_covers(self._shared_stream_filter, dict(candidate_filter))
        ):
            return  # Existing stream is sufficient.

        new_filter = self._compute_current_union(extra=candidate_filter)
        new_stream = self._transport.open_event_stream(
            self._filter_with_since(new_filter)
        )
        old_stream = self._shared_stream
        self._shared_stream = new_stream
        self._shared_stream_filter = new_filter
        # Await the new stream's ready future so the HTTP connection is
        # established before we schedule the old stream's close. This ensures
        # old and new are simultaneously open during the rotation window.
        await new_stream.ready
        if old_stream is not None:
            # Schedule the old stream's close as a separate task so the
            # caller doesn't pay close() latency in the rotation hot path.
            asyncio.create_task(_close_after(old_stream))  # noqa: RUF006

    def _compute_current_union(
        self, extra: SubscribeParams | None = None
    ) -> dict[str, Any]:
        from langgraph_sdk.stream.subscription import compute_union_filter

        filters: list[dict[str, Any]] = [
            dict(sub.params) for sub in self._subscriptions.values()
        ]
        if extra is not None:
            filters.append(dict(extra))
        return compute_union_filter(filters)

    # ------------------------------------------------------------------
    # Cursor tracking
    # ------------------------------------------------------------------

    def observe_applied_through_seq(self, seq: Any) -> None:
        """Advance the reconnect cursor from a command response meta sequence."""
        self._observe_seq(seq)

    def _observe_event(self, event: Event) -> None:
        self._observe_seq(event.get("seq"))

    def _observe_seq(self, seq: Any) -> None:
        if isinstance(seq, int) and (self._cursor is None or seq > self._cursor):
            self._cursor = seq

    def _filter_with_since(self, params: dict[str, Any]) -> dict[str, Any]:
        out = dict(params)
        if self._cursor is not None:
            out["since"] = self._cursor
        return out

    # ------------------------------------------------------------------
    # Dedup iterator
    # ------------------------------------------------------------------

    async def _dedup_iter(self, source: AsyncIterator[Event]) -> AsyncIterator[Event]:
        async for event in source:
            event_id = event.get("event_id")
            if event_id is not None:
                if event_id in self._seen_event_ids:
                    continue
                self._seen_event_ids.add(event_id)
            self._observe_event(event)
            yield event

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def close(self) -> None:
        """Tear down the controller: cancel fan-out task and close shared stream. Idempotent."""
        if self._closed:
            return
        self._closed = True
        if self._fanout_task is not None:
            self._fanout_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self._fanout_task
        if self._shared_stream is not None:
            await self._shared_stream.close()
