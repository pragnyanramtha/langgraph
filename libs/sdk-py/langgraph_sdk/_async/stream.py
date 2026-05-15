"""Async thread-centric streaming surface for the v3 protocol.

`AsyncThreadStream` is an async context manager that owns a
`ProtocolSseTransport` for one thread, dispatches commands (`run.start`,
`run.respond`), exposes typed subscriptions over a single shared SSE
(`subscribe`, `events`), surfaces lifecycle state (`interrupted`,
`interrupts`) via an always-on lifecycle watcher SSE, and provides typed
projections (`thread.values`, `thread.messages`, `thread.tool_calls`,
`thread.extensions`).

Direct port of `libs/sdk/src/client/stream/index.ts`.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncGenerator, AsyncIterator, Generator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_core.language_models.chat_model_stream import AsyncChatModelStream
from langchain_protocol import Event, SubscribeParams

from langgraph_sdk._async.http import HttpClient
from langgraph_sdk.schema import QueryParamTypes
from langgraph_sdk.stream.controller import StreamController, _Subscription
from langgraph_sdk.stream.transport import (
    AsyncProtocolTransport,
    EventStreamHandle,
    ProtocolSseTransport,
    ProtocolWebSocketTransport,
)


class InterruptPayload(TypedDict):
    """Payload surfaced when the server requests human input for a thread."""

    interrupt_id: str
    value: Any
    namespace: list[str]


@dataclass
class _RunTerminal:
    """Terminal state record resolved into `_run_done` on lifecycle completion."""

    status: Literal["completed", "errored"]
    error: BaseException | None = None


# All public protocol channels used by the raw `events`/`subscribe` surface.
# Typed projections open narrower channel filters on the shared SSE.
_ALL_CHANNELS: list[str] = [
    "values",
    "updates",
    "messages",
    "tools",
    "lifecycle",
    "input",
    "checkpoints",
    "tasks",
    "custom",
]


def _exact_namespace_params(
    channels: list[str],
    namespace: list[str],
) -> SubscribeParams:
    return {
        "channels": channels,
        "namespaces": [list(namespace)],
        "depth": 0,
    }


def _event_namespace(params_field: Any) -> list[str]:
    if not isinstance(params_field, dict):
        return []
    namespace = params_field.get("namespace") or []
    return list(namespace) if isinstance(namespace, list) else []


class _AgentModule:
    """Assistant graph helpers scoped to one thread stream."""

    def __init__(self, owner: AsyncThreadStream) -> None:
        self._owner = owner

    async def get_tree(
        self,
        *,
        xray: int | bool = False,
        headers: Mapping[str, str] | None = None,
        params: QueryParamTypes | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        if self._owner._closed:
            raise RuntimeError("AsyncThreadStream is closed.")
        query_params: dict[str, Any] = {"xray": xray}
        if params:
            query_params.update(dict(params))
        request_headers = {**self._owner._headers, **dict(headers or {})}
        return await self._owner._http.get(
            f"/assistants/{self._owner.assistant_id}/graph",
            params=query_params,
            headers=request_headers or None,
        )


class RunModule:
    """Command dispatcher for `run.start`.

    Bound to one `AsyncThreadStream`; accesses its transport and id allocator.
    """

    def __init__(self, owner: AsyncThreadStream) -> None:
        self._owner = owner

    async def start(
        self,
        *,
        input: Any = None,
        config: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send `run.start` to the server. Returns the result (`{"run_id": ...}`)."""
        params: dict[str, Any] = {"assistant_id": self._owner.assistant_id}
        if input is not None:
            params["input"] = input
        if config is not None:
            params["config"] = config
        if metadata is not None:
            params["metadata"] = metadata
        loop = asyncio.get_running_loop()
        gate: asyncio.Future[None] = loop.create_future()
        self._owner._run_start_ready = gate
        try:
            result = await self._owner._send_command("run.start", params)
            if not gate.done():
                gate.set_result(None)
            self._owner._run_seen = True
            return result
        except BaseException as err:
            # Why: gate MUST reject on any exit type, including CancelledError,
            # so awaiters see the failure rather than hanging indefinitely.
            if not gate.done():
                gate.set_exception(err)
            raise
        finally:
            # Why: concurrent run.start calls (multitask_strategy="enqueue")
            # can replace _run_start_ready before our finally fires.
            # Identity-check before clearing so the later call's gate isn't stomped.
            if self._owner._run_start_ready is gate:
                self._owner._run_start_ready = None
            # Why: if the gate stored an exception that no awaiter consumed,
            # retrieve it here to suppress asyncio's GC warning. The exception
            # is already propagated to our caller via the `raise` above.
            if gate.done() and not gate.cancelled():
                gate.exception()

    async def respond(
        self,
        response: Any,
        *,
        interrupt_id: str | None = None,
    ) -> dict[str, Any]:
        """Reply to a server-side interrupt and resume the run.

        Args:
            response: the response value forwarded as `params.response` on the
                wire (protocol field name).
            interrupt_id: optional explicit id. When omitted, requires exactly
                one outstanding interrupt and uses its id.

        Raises:
            RuntimeError: no outstanding interrupts; `interrupt_id` is None but
                multiple interrupts are outstanding; or the explicit
                `interrupt_id` doesn't match any outstanding interrupt.
        """
        outstanding = self._owner.interrupts
        if interrupt_id is None:
            if len(outstanding) == 0:
                raise RuntimeError(
                    "thread.run.respond: no outstanding interrupt. Provide an "
                    "explicit `interrupt_id` or wait for `thread.interrupted`."
                )
            if len(outstanding) > 1:
                ids = [p["interrupt_id"] for p in outstanding]
                raise RuntimeError(
                    f"thread.run.respond: ambiguous — {len(outstanding)} "
                    f"outstanding interrupts ({ids!r}). Provide an explicit "
                    "`interrupt_id`."
                )
            match = outstanding[0]
        else:
            match = next(
                (p for p in outstanding if p["interrupt_id"] == interrupt_id),
                None,
            )
            if match is None:
                raise RuntimeError(
                    f"thread.run.respond: interrupt_id {interrupt_id!r} does not "
                    "match any outstanding interrupt in `thread.interrupts`."
                )
        params = {
            "interrupt_id": match["interrupt_id"],
            "namespace": match["namespace"],
            "response": response,
        }
        return await self._owner._send_command("input.respond", params)


class _OutputAwaitable:
    """Awaitable that waits for lifecycle completion then fetches durable thread state.

    Multiple awaiters share one underlying task (idempotent task caching).
    """

    def __init__(self, thread: AsyncThreadStream) -> None:
        self._thread = thread
        self._task: asyncio.Task[Any] | None = None

    def __await__(self) -> Generator[Any, None, Any]:
        return self._get_task().__await__()

    def _get_task(self) -> asyncio.Task[Any]:
        # Cancelled tasks are re-created (caller can retry); errored tasks are kept so
        # second awaiters share the same error without a duplicate REST call.
        if self._task is None or (self._task.done() and self._task.cancelled()):
            self._task = asyncio.create_task(self._fetch())
        return self._task

    async def _fetch(self) -> Any:
        """Fetch terminal thread state, waiting for the lifecycle if needed."""
        # Fast path: explicit thread_id with no run in flight — state may already
        # be terminal so we can skip the lifecycle wait entirely.
        if self._thread._can_return_existing_state_immediately():
            state = await self._thread._fetch_state()
            if self._thread._state_is_terminal(state):
                return state["values"]

        # Normal path: wait for the lifecycle terminal signal.
        terminal = await self._thread._wait_for_run_done()
        if terminal.error is not None:
            raise terminal.error
        state = await self._thread._fetch_state()
        return state["values"]


class _ValuesProjection:
    """Typed projection for `thread.values`.

    Supports both `await thread.values` (delegates to `thread.output`) and
    `async for snapshot in thread.values` (REST snapshot then live stream events).
    Each `async for` loop creates an independent iterator with its own subscription
    and REST fetch — no shared buffer or deduplication across iterators.
    """

    def __init__(self, thread: AsyncThreadStream) -> None:
        self._thread = thread

    def __await__(self) -> Generator[Any, None, Any]:
        """Await terminal state values; equivalent to `await thread.output`."""
        return self._thread.output.__await__()

    def __aiter__(self) -> AsyncIterator[Any]:
        """Iterate over state snapshots: REST state first, then live values events."""
        return self._values_iter()

    async def _values_iter(self) -> AsyncGenerator[Any, None]:
        if self._thread._transport is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        params: SubscribeParams = {"channels": ["values"]}
        sub = self._thread._register_subscription(params)
        try:
            await self._thread._reconcile_stream(params)
            self._thread._ensure_fanout_running()
            # Stream is ready; fetch current REST state as first snapshot.
            state = await self._thread._fetch_state()
            yield state["values"]
            # Yield subsequent snapshots from the live subscription queue.
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                params_field = item.get("params") or {}
                data = (
                    params_field.get("data") if isinstance(params_field, dict) else None
                )
                if data is not None:
                    yield data
        finally:
            self._thread._unregister_subscription(sub.id)


class _MessagesProjection:
    """Typed projection for root-scope `thread.messages`.

    Iterating yields one `AsyncChatModelStream` per message-start event.
    Each iterator owns its own `messages` subscription and routes events
    from the root namespace only.
    """

    def __init__(
        self, thread: AsyncThreadStream, namespace: list[str] | None = None
    ) -> None:
        self._thread = thread
        self._namespace = list(namespace or [])

    def __aiter__(self) -> AsyncIterator[AsyncChatModelStream]:
        return self._messages_iter()

    async def _messages_iter(self) -> AsyncGenerator[AsyncChatModelStream, None]:
        if self._thread._transport is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        # If the subgraphs projection already ran (and consumed messages events
        # from the shared SSE), drain its root inbox rather than opening a new
        # subscription. Dedup prevents the SSE from replaying those events.
        root_inbox = self._thread._root_messages_inbox if not self._namespace else None
        if root_inbox is not None:
            async for stream in self._drain_inbox(root_inbox):
                yield stream
            return
        params = _exact_namespace_params(["messages"], self._namespace)
        sub = self._thread._register_subscription(params)
        active: dict[str, AsyncChatModelStream] = {}
        try:
            await self._thread._reconcile_stream(params)
            self._thread._ensure_fanout_running()
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                params_field = item.get("params") or {}
                if _event_namespace(params_field) != self._namespace:
                    continue
                data = (
                    params_field.get("data") if isinstance(params_field, dict) else None
                )
                if not isinstance(data, dict):
                    continue
                event_type = data.get("event")
                if event_type == "message-start":
                    message_id = _message_event_id(data)
                    key = _message_route_key(data, fallback=message_id)
                    metadata = (
                        data.get("metadata")
                        if isinstance(data.get("metadata"), dict)
                        else {}
                    )
                    stream = AsyncChatModelStream(
                        namespace=list(self._namespace),
                        node=metadata.get("langgraph_node") if metadata else None,
                        message_id=message_id,
                    )
                    active[key] = stream
                    self._thread._register_active_message_stream(stream)
                    stream.dispatch(data)
                    yield stream
                else:
                    key = _message_route_key(data)
                    stream = active.get(key)
                    if stream is None and len(active) == 1:
                        stream = next(iter(active.values()))
                    if stream is None:
                        continue
                    stream.dispatch(data)
                    if event_type in ("message-finish", "error"):
                        self._thread._unregister_active_message_stream(stream)
                        for route_key, candidate in list(active.items()):
                            if candidate is stream:
                                del active[route_key]
        finally:
            for stream in active.values():
                self._thread._unregister_active_message_stream(stream)
            self._thread._unregister_subscription(sub.id)

    async def _drain_inbox(
        self, inbox: asyncio.Queue[Event | None]
    ) -> AsyncGenerator[AsyncChatModelStream, None]:
        """Drain a pre-filled inbox of messages events, yielding one stream per message."""
        from langchain_core.language_models.chat_model_stream import (
            AsyncChatModelStream,
        )

        active: dict[str, AsyncChatModelStream] = {}
        try:
            while True:
                item = await inbox.get()
                if item is None:
                    return
                params_field = item.get("params") or {}
                data = (
                    params_field.get("data") if isinstance(params_field, dict) else None
                )
                if not isinstance(data, dict):
                    continue
                event_type = data.get("event")
                if event_type == "message-start":
                    message_id = _message_event_id(data)
                    key = _message_route_key(data, fallback=message_id)
                    metadata = (
                        data.get("metadata")
                        if isinstance(data.get("metadata"), dict)
                        else {}
                    )
                    stream = AsyncChatModelStream(
                        namespace=list(self._namespace),
                        node=metadata.get("langgraph_node") if metadata else None,
                        message_id=message_id,
                    )
                    active[key] = stream
                    self._thread._register_active_message_stream(stream)
                    stream.dispatch(data)
                    yield stream
                else:
                    key = _message_route_key(data)
                    stream = active.get(key)
                    if stream is None and len(active) == 1:
                        stream = next(iter(active.values()))
                    if stream is None:
                        continue
                    stream.dispatch(data)
                    if event_type in ("message-finish", "error"):
                        self._thread._unregister_active_message_stream(stream)
                        for route_key, candidate in list(active.items()):
                            if candidate is stream:
                                del active[route_key]
        finally:
            for stream in active.values():
                self._thread._unregister_active_message_stream(stream)


def _message_event_id(data: dict[str, Any]) -> str | None:
    message_id = data.get("id") or data.get("message_id")
    return str(message_id) if message_id is not None else None


def _message_route_key(data: dict[str, Any], fallback: str | None = None) -> str:
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    run_id = metadata.get("run_id") if metadata else None
    message_id = _message_event_id(data)
    if run_id is not None:
        return f"run:{run_id}"
    if message_id is not None:
        return f"message:{message_id}"
    if fallback is not None:
        return f"message:{fallback}"
    return "__single__"


SubgraphStatus = Literal["started", "completed", "failed", "interrupted"]


def _parse_namespace_segment(segment: str) -> tuple[str, str | None]:
    name, sep, task_id = segment.partition(":")
    return name, task_id if sep else None


def _terminal_from_tasks_result(
    data: dict[str, Any],
) -> tuple[SubgraphStatus, str | None]:
    if data.get("interrupts"):
        return "interrupted", None
    error = data.get("error")
    if error:
        return "failed", str(error)
    return "completed", None


def _is_direct_child(namespace: list[str], scope: tuple[str, ...]) -> bool:
    return len(namespace) == len(scope) + 1 and tuple(namespace[: len(scope)]) == scope


def _subgraph_subscription_params(scope: tuple[str, ...]) -> SubscribeParams:
    # Subscribe to tasks + messages + tools without a depth limit so that all
    # descendant-namespace events are captured in one SSE and buffered into each
    # child handle's inbox. This avoids a second SSE open (and the dedup-set
    # conflict that would prevent replaying already-seen event_ids).
    return {
        "channels": ["messages", "tasks", "tools"],
        "namespaces": [list(scope)],
    }


class ScopedStreamHandle:
    """Scoped streaming handle for one discovered child invocation."""

    def __init__(
        self,
        *,
        thread: AsyncThreadStream,
        path: tuple[str, ...],
        graph_name: str | None,
        trigger_call_id: str | None,
    ) -> None:
        self._thread = thread
        self.path = path
        self.namespace = list(path)
        self.graph_name = graph_name
        self.trigger_call_id = trigger_call_id
        self.status: SubgraphStatus = "started"
        self.error: str | None = None
        # Per-channel inboxes: events captured by the parent _SubgraphsProjection
        # while the SSE was alive. Child projections drain these after the parent
        # finishes so sequential consumption works without a second SSE open.
        self._messages_inbox: asyncio.Queue[Event | None] = asyncio.Queue()
        self._tools_inbox: asyncio.Queue[Event | None] = asyncio.Queue()
        self._tasks_inbox: asyncio.Queue[Event | None] = asyncio.Queue()
        self.messages = _HandleMessagesProjection(self)
        self.tool_calls = _HandleToolCallsProjection(self)
        self.subgraphs = _HandleSubgraphsProjection(self)
        self.subagents = self.subgraphs
        self.extensions = _ExtensionsProjection(thread, namespace=list(path))

    def _push_event(self, event: Event) -> None:
        """Route a descendant event into the appropriate channel inbox."""
        method = event.get("method")
        if method == "messages":
            self._messages_inbox.put_nowait(event)
        elif method == "tools":
            self._tools_inbox.put_nowait(event)
        elif method == "tasks":
            self._tasks_inbox.put_nowait(event)

    def _close_inboxes(self) -> None:
        """Signal EOF on all channel inboxes."""
        self._messages_inbox.put_nowait(None)
        self._tools_inbox.put_nowait(None)
        self._tasks_inbox.put_nowait(None)

    def _finish(self, status: SubgraphStatus, error: str | None = None) -> None:
        if self.status != "started":
            return
        self.status = status
        self.error = error
        self._close_inboxes()


class _HandleMessagesProjection:
    """Messages projection that drains a `ScopedStreamHandle`'s messages inbox."""

    def __init__(self, handle: ScopedStreamHandle) -> None:
        self._handle = handle

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._messages_iter()

    async def _messages_iter(self) -> AsyncGenerator[Any, None]:
        from langchain_core.language_models.chat_model_stream import (
            AsyncChatModelStream,
        )

        active: dict[str, AsyncChatModelStream] = {}
        while True:
            item = await self._handle._messages_inbox.get()
            if item is None:
                return
            params_field = item.get("params") or {}
            ns = _event_namespace(params_field)
            if ns != self._handle.namespace:
                continue
            data = params_field.get("data") if isinstance(params_field, dict) else None
            if not isinstance(data, dict):
                continue
            event_type = data.get("event")
            if event_type == "message-start":
                message_id = _message_event_id(data)
                key = _message_route_key(data, fallback=message_id)
                metadata = (
                    data.get("metadata")
                    if isinstance(data.get("metadata"), dict)
                    else {}
                )
                stream = AsyncChatModelStream(
                    namespace=list(self._handle.namespace),
                    node=metadata.get("langgraph_node") if metadata else None,
                    message_id=message_id,
                )
                active[key] = stream
                stream.dispatch(data)
                yield stream
            else:
                key = _message_route_key(data)
                stream = active.get(key)
                if stream is None and len(active) == 1:
                    stream = next(iter(active.values()))
                if stream is None:
                    continue
                stream.dispatch(data)
                if event_type in ("message-finish", "error"):
                    for route_key, candidate in list(active.items()):
                        if candidate is stream:
                            del active[route_key]


class _HandleToolCallsProjection:
    """Tool calls projection that drains a `ScopedStreamHandle`'s tools inbox."""

    def __init__(self, handle: ScopedStreamHandle) -> None:
        self._handle = handle

    def __aiter__(self) -> AsyncIterator[Any]:
        return self._tool_calls_iter()

    async def _tool_calls_iter(self) -> AsyncGenerator[Any, None]:
        active: dict[str, ToolCallHandle] = {}
        while True:
            item = await self._handle._tools_inbox.get()
            if item is None:
                err = RuntimeError(
                    "Tool call stream closed before terminal tool event."
                )
                for handle in active.values():
                    handle._fail(err)
                return
            params_field = item.get("params") or {}
            ns = _event_namespace(params_field)
            if ns != self._handle.namespace:
                continue
            data = params_field.get("data") if isinstance(params_field, dict) else None
            if not isinstance(data, dict):
                continue
            event_type = data.get("event")
            tool_call_id = data.get("tool_call_id")
            if not isinstance(tool_call_id, str):
                continue
            if event_type == "tool-started":
                tool_name = data.get("tool_name")
                if not isinstance(tool_name, str):
                    tool_name = ""
                handle = ToolCallHandle(
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    input=data.get("input"),
                    namespace=list(self._handle.namespace),
                )
                active[tool_call_id] = handle
                yield handle
            elif event_type == "tool-output-delta":
                handle = active.get(tool_call_id)
                delta = data.get("delta")
                if handle is not None and isinstance(delta, str):
                    handle._push_delta(delta)
            elif event_type == "tool-finished":
                handle = active.pop(tool_call_id, None)
                if handle is not None:
                    handle._finish(data.get("output"))
            elif event_type == "tool-error":
                handle = active.pop(tool_call_id, None)
                if handle is not None:
                    message = data.get("message")
                    handle._fail(
                        RuntimeError(str(message) if message else "Tool call errored")
                    )


class _HandleSubgraphsProjection:
    """Subgraphs projection that drains a `ScopedStreamHandle`'s tasks inbox."""

    def __init__(self, handle: ScopedStreamHandle) -> None:
        self._handle = handle

    def __aiter__(self) -> AsyncIterator[ScopedStreamHandle]:
        return self._subgraphs_iter()

    def _route_sibling_inboxes_to_grandchildren(
        self,
        active: dict[tuple[str, ...], ScopedStreamHandle],
    ) -> None:
        """Drain non-blocking events from parent's messages/tools inboxes to grandchildren.

        Called after each tasks event so grandchild handles receive events that
        were enqueued in the parent handle's inboxes before (or just after) the
        grandchild was discovered.
        """
        parent = self._handle
        for inbox_attr, grandchild_attr in (
            ("_messages_inbox", "_messages_inbox"),
            ("_tools_inbox", "_tools_inbox"),
        ):
            inbox: asyncio.Queue[Event | None] = getattr(parent, inbox_attr)
            staging: list[Event | None] = []
            # Drain without blocking.
            while not inbox.empty():
                staging.append(inbox.get_nowait())
            for event in staging:
                if event is None:
                    # Re-queue the EOF sentinel — it belongs to the parent inbox consumer.
                    inbox.put_nowait(None)
                    continue
                event_params = event.get("params") or {}
                ns_tuple = tuple(_event_namespace(event_params))
                routed = False
                for _child_path, grandchild in active.items():
                    grandchild_len = len(grandchild.path)
                    if (
                        len(ns_tuple) >= grandchild_len
                        and ns_tuple[:grandchild_len] == grandchild.path
                    ):
                        gc_inbox: asyncio.Queue[Event | None] = getattr(
                            grandchild, grandchild_attr
                        )
                        gc_inbox.put_nowait(event)
                        routed = True
                        break
                if not routed:
                    # Not a grandchild event — put it back for the handle projection.
                    inbox.put_nowait(event)

    async def _subgraphs_iter(self) -> AsyncGenerator[ScopedStreamHandle, None]:
        seen: set[tuple[str, ...]] = set()
        active: dict[tuple[str, ...], ScopedStreamHandle] = {}
        scope = self._handle.path
        while True:
            item = await self._handle._tasks_inbox.get()
            if item is None:
                for child in active.values():
                    if child.status == "started":
                        child._finish("completed")
                return
            params_field = item.get("params") or {}
            namespace = _event_namespace(params_field)
            data = params_field.get("data") if isinstance(params_field, dict) else None
            if not isinstance(data, dict):
                # Still drain sibling inboxes even if this tasks event is malformed.
                self._route_sibling_inboxes_to_grandchildren(active)
                continue
            if "result" in data:
                result_id = data.get("id")
                if not result_id:
                    self._route_sibling_inboxes_to_grandchildren(active)
                    continue
                parent_path = tuple(namespace)
                for child_path, child_handle in list(active.items()):
                    if child_path[:-1] != parent_path:
                        continue
                    if child_handle.trigger_call_id != result_id:
                        continue
                    status, error = _terminal_from_tasks_result(data)
                    child_handle._finish(status, error)
                    del active[child_path]
                self._route_sibling_inboxes_to_grandchildren(active)
                continue
            if not _is_direct_child(namespace, scope):
                self._route_sibling_inboxes_to_grandchildren(active)
                continue
            path = tuple(namespace)
            if path in seen:
                self._route_sibling_inboxes_to_grandchildren(active)
                continue
            seen.add(path)
            graph_name, trigger_call_id = _parse_namespace_segment(path[-1])
            child_handle = ScopedStreamHandle(
                thread=self._handle._thread,
                path=path,
                graph_name=graph_name or None,
                trigger_call_id=trigger_call_id,
            )
            active[path] = child_handle
            # Drain sibling inboxes now that the new grandchild is registered.
            self._route_sibling_inboxes_to_grandchildren(active)
            yield child_handle


class _SubgraphsProjection:
    """Discover direct child invocations for a namespace scope."""

    def __init__(self, thread: AsyncThreadStream, scope: tuple[str, ...] = ()) -> None:
        self._thread = thread
        self._scope = scope

    def __aiter__(self) -> AsyncIterator[ScopedStreamHandle]:
        return self._subgraphs_iter()

    async def _subgraphs_iter(self) -> AsyncGenerator[ScopedStreamHandle, None]:
        if self._thread._transport is None:
            raise RuntimeError("AsyncThreadStream not entered - use `async with`.")
        params = _subgraph_subscription_params(self._scope)
        sub = self._thread._register_subscription(params)
        seen: set[tuple[str, ...]] = set()
        active: dict[tuple[str, ...], ScopedStreamHandle] = {}
        # Activate root inbox so scope-level messages events consumed here are
        # forwarded to `thread.messages` even after the shared SSE ends.
        root_inbox: asyncio.Queue[Event | None] | None = (
            self._thread._activate_root_messages_inbox() if not self._scope else None
        )
        try:
            await self._thread._reconcile_stream(params)
            self._thread._ensure_fanout_running()
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                params_field = item.get("params") or {}
                namespace = _event_namespace(params_field)
                data = (
                    params_field.get("data") if isinstance(params_field, dict) else None
                )
                if not isinstance(data, dict):
                    continue
                method = item.get("method")

                # Route events at a child namespace (or deeper) to that child
                # handle's channel inbox so sequential child-projection
                # consumption works without opening a second SSE.
                ns_tuple = tuple(namespace)
                routed_to_child = False
                for child_path, child_handle in active.items():
                    child_len = len(child_path)
                    if (
                        len(ns_tuple) >= child_len
                        and ns_tuple[:child_len] == child_path
                    ):
                        child_handle._push_event(item)
                        routed_to_child = True
                        break

                # Scope-level messages events are not routed to any child; forward
                # them to the root inbox so `thread.messages` can drain them after
                # this projection finishes (dedup prevents the SSE from replaying).
                if (
                    not routed_to_child
                    and root_inbox is not None
                    and method == "messages"
                    and tuple(namespace) == self._scope
                ):
                    root_inbox.put_nowait(item)

                if method == "tasks":
                    if "result" in data:
                        self._apply_tasks_result(namespace, data, active)
                    elif _is_direct_child(namespace, self._scope):
                        path = tuple(namespace)
                        if path not in seen:
                            seen.add(path)
                            graph_name, trigger_call_id = _parse_namespace_segment(
                                path[-1]
                            )
                            handle = ScopedStreamHandle(
                                thread=self._thread,
                                path=path,
                                graph_name=graph_name or None,
                                trigger_call_id=trigger_call_id,
                            )
                            active[path] = handle
                            yield handle
        finally:
            for handle in active.values():
                if handle.status == "started":
                    handle._finish("completed")
            self._thread._unregister_subscription(sub.id)
            if root_inbox is not None:
                root_inbox.put_nowait(None)

    def _apply_tasks_result(
        self,
        namespace: list[str],
        data: dict[str, Any],
        active: dict[tuple[str, ...], ScopedStreamHandle],
    ) -> None:
        result_id = data.get("id")
        if not result_id:
            return
        parent_path = tuple(namespace)
        for child_path, handle in list(active.items()):
            if child_path[:-1] != parent_path:
                continue
            if handle.trigger_call_id != result_id:
                continue
            status, error = _terminal_from_tasks_result(data)
            handle._finish(status, error)
            del active[child_path]


class ToolCallHandle:
    """Async handle for one root-scope tool call."""

    def __init__(
        self,
        *,
        tool_call_id: str,
        name: str,
        input: Any = None,
        namespace: list[str] | None = None,
    ) -> None:
        self.tool_call_id = tool_call_id
        self.name = name
        self.input = input
        self.namespace = list(namespace or [])
        self.done = False
        self.error: BaseException | None = None
        loop = asyncio.get_running_loop()
        self.output: asyncio.Future[Any] = loop.create_future()
        self._deltas: asyncio.Queue[str | None] = asyncio.Queue()

    @property
    def deltas(self) -> AsyncIterator[str]:
        """Stream tool output deltas emitted before the terminal event."""
        return self._delta_iter()

    async def _delta_iter(self) -> AsyncGenerator[str, None]:
        while True:
            item = await self._deltas.get()
            if item is None:
                return  # errors surface via output, not deltas
            yield item

    def _push_delta(self, delta: str) -> None:
        if self.done:
            return
        self._deltas.put_nowait(delta)

    def _finish(self, output: Any) -> None:
        if self.done:
            return
        self.done = True
        if not self.output.done():
            self.output.set_result(output)
        self._deltas.put_nowait(None)

    def _fail(self, err: BaseException) -> None:
        if self.done:
            return
        self.done = True
        self.error = err
        if not self.output.done():
            self.output.set_exception(err)
        self._deltas.put_nowait(None)


class _ToolCallsProjection:
    """Typed projection for root-scope `thread.tool_calls`."""

    def __init__(
        self, thread: AsyncThreadStream, namespace: list[str] | None = None
    ) -> None:
        self._thread = thread
        self._namespace = list(namespace or [])

    def __aiter__(self) -> AsyncIterator[ToolCallHandle]:
        return self._tool_calls_iter()

    async def _tool_calls_iter(self) -> AsyncGenerator[ToolCallHandle, None]:
        if self._thread._transport is None:
            raise RuntimeError("AsyncThreadStream not entered - use `async with`.")
        params = _exact_namespace_params(["tools"], self._namespace)
        sub = self._thread._register_subscription(params)
        active: dict[str, ToolCallHandle] = {}
        try:
            await self._thread._reconcile_stream(params)
            self._thread._ensure_fanout_running()
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                params_field = item.get("params") or {}
                if _event_namespace(params_field) != self._namespace:
                    continue
                data = (
                    params_field.get("data") if isinstance(params_field, dict) else None
                )
                if not isinstance(data, dict):
                    continue
                event_type = data.get("event")
                tool_call_id = data.get("tool_call_id")
                if not isinstance(tool_call_id, str):
                    continue

                if event_type == "tool-started":
                    tool_name = data.get("tool_name")
                    if not isinstance(tool_name, str):
                        tool_name = ""
                    handle = ToolCallHandle(
                        tool_call_id=tool_call_id,
                        name=tool_name,
                        input=data.get("input"),
                        namespace=list(self._namespace),
                    )
                    active[tool_call_id] = handle
                    self._thread._register_active_tool_call(handle)
                    yield handle
                elif event_type == "tool-output-delta":
                    handle = active.get(tool_call_id)
                    delta = data.get("delta")
                    if handle is not None and isinstance(delta, str):
                        handle._push_delta(delta)
                elif event_type == "tool-finished":
                    handle = active.pop(tool_call_id, None)
                    if handle is not None:
                        self._thread._unregister_active_tool_call(handle)
                        handle._finish(data.get("output"))
                elif event_type == "tool-error":
                    handle = active.pop(tool_call_id, None)
                    if handle is not None:
                        self._thread._unregister_active_tool_call(handle)
                        message = data.get("message")
                        handle._fail(
                            RuntimeError(
                                str(message) if message else "Tool call errored"
                            )
                        )
        finally:
            # Wait for _run_done before failing remaining handles. The lifecycle
            # watcher may call _fail_active_tool_calls before this iterator
            # registers handles (if lifecycle_errored arrives first), so reading
            # the terminal error directly from _run_done is the reliable path.
            run_done = self._thread._run_done
            if run_done is not None and not run_done.done():
                with contextlib.suppress(
                    asyncio.TimeoutError, asyncio.CancelledError, Exception
                ):
                    await asyncio.wait_for(asyncio.shield(run_done), timeout=1.0)
            terminal_err: BaseException | None = None
            if run_done is not None and run_done.done() and not run_done.cancelled():
                terminal = run_done.result()
                terminal_err = terminal.error
            err = (
                terminal_err
                if terminal_err is not None
                else RuntimeError("Tool call stream closed before terminal tool event.")
            )
            for handle in active.values():
                self._thread._unregister_active_tool_call(handle)
                handle._fail(err)
            self._thread._unregister_subscription(sub.id)


class _ExtensionsProjection:
    """Mapping from extension name to custom event payload stream."""

    def __init__(self, thread: AsyncThreadStream, namespace: list[str]) -> None:
        self._thread = thread
        self._namespace = namespace

    def __getitem__(self, name: str) -> _ExtensionProjection:
        if not name:
            raise ValueError("extension name must be non-empty.")
        return _ExtensionProjection(self._thread, name=name, namespace=self._namespace)


class _ExtensionProjection:
    def __init__(
        self,
        thread: AsyncThreadStream,
        *,
        name: str,
        namespace: list[str],
    ) -> None:
        self._thread = thread
        self._name = name
        self._namespace = namespace

    def __aiter__(self) -> AsyncIterator[dict[str, Any]]:
        return self._iter()

    async def _iter(self) -> AsyncGenerator[dict[str, Any], None]:
        params: SubscribeParams = {"channels": [f"custom:{self._name}"]}
        if self._namespace:
            params["namespaces"] = [self._namespace]
        sub = self._thread._register_subscription(params)
        try:
            if self._thread._closed:
                return
            await self._thread._reconcile_stream(params)
            self._thread._ensure_fanout_running()
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                event_params = item.get("params") or {}
                data = (
                    event_params.get("data") if isinstance(event_params, dict) else None
                )
                if isinstance(data, dict):
                    yield data
        finally:
            self._thread._unregister_subscription(sub.id)


class AsyncThreadStream:
    """Async context manager for one thread's v3 streaming session.

    Construct via `client.threads.stream(thread_id=None, *, assistant_id, ...)`
    rather than instantiating directly.
    """

    def __init__(
        self,
        *,
        http: HttpClient,
        thread_id: str,
        assistant_id: str,
        headers: Mapping[str, str] | None = None,
        explicit_thread_id: bool = False,
        transport_kind: Literal["sse", "websocket"] = "sse",
    ) -> None:
        self._http = http
        self._headers = dict(headers or {})
        self.thread_id = thread_id
        self.assistant_id = assistant_id
        self._explicit_thread_id = explicit_thread_id
        self._transport_kind = transport_kind
        self._closed = False
        self._transport: AsyncProtocolTransport | None = None
        self._controller: StreamController | None = None
        self._events_handle: AsyncIterator[Event] | None = None
        self._next_command_id = 1
        self.interrupted: bool = False
        self.interrupts: list[InterruptPayload] = []
        self._lifecycle_watcher_task: asyncio.Task[None] | None = None
        self._lifecycle_watcher_handle: EventStreamHandle | None = None
        self._lifecycle_cursor: int | None = None
        self._lifecycle_max_reconnect_attempts = 5
        self._run_start_ready: asyncio.Future[None] | None = None
        self._run_seen: bool = False
        self._run_done: asyncio.Future[_RunTerminal] | None = None
        self._active_message_streams: set[AsyncChatModelStream] = set()
        self._active_tool_calls: set[ToolCallHandle] = set()
        # Root-scope inbox: populated by `_SubgraphsProjection` when it consumes
        # messages events at namespace `[]` so that `thread.messages` can drain
        # them even after the shared SSE has ended (dedup prevents replay).
        self._root_messages_inbox: asyncio.Queue[Event | None] | None = None
        self.run = RunModule(self)
        self.agent = _AgentModule(self)
        self.output = _OutputAwaitable(self)
        self.values = _ValuesProjection(self)
        self.messages = _MessagesProjection(self, namespace=[])
        self.tool_calls = _ToolCallsProjection(self, namespace=[])
        self.subgraphs = _SubgraphsProjection(self, scope=())
        self.subagents = self.subgraphs
        self.extensions = _ExtensionsProjection(self, namespace=[])

    async def __aenter__(self) -> AsyncThreadStream:
        if self._closed:
            raise RuntimeError("AsyncThreadStream is closed and cannot be re-entered.")
        transport_cls = (
            ProtocolWebSocketTransport
            if self._transport_kind == "websocket"
            else ProtocolSseTransport
        )
        self._transport = transport_cls(
            client=self._http.client,
            thread_id=self.thread_id,
            headers=self._headers,
        )
        self._controller = StreamController(self._transport, self._await_run_start_gate)
        # Create the run-done future here (async context guarantees a running loop).
        self._run_done = asyncio.get_running_loop().create_future()
        # Start the lifecycle watcher immediately so reattach and thread.output
        # work without a preceding run.start call.
        self._ensure_lifecycle_watcher_running()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    @property
    def events(self) -> AsyncIterator[Event]:
        """Raw async iterator of every `Event` the server emits for this thread.

        Equivalent to `self.subscribe(_ALL_CHANNELS)`. Kept for API stability;
        prefer `subscribe(...)` with a narrower filter when you know what you
        want.
        """
        if self._transport is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        if self._events_handle is None:
            self._events_handle = self.subscribe(_ALL_CHANNELS)
        return self._events_handle

    async def close(self) -> None:
        """Tear down the thread stream. Idempotent."""
        if self._closed:
            return
        self._closed = True
        # Cancel _run_done so thread.output doesn't wait forever on close.
        run_done = self._run_done
        if run_done is not None and not run_done.done():
            run_done.cancel()
        if self._lifecycle_watcher_task is not None:
            self._lifecycle_watcher_task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await self._lifecycle_watcher_task
        if self._lifecycle_watcher_handle is not None:
            await self._lifecycle_watcher_handle.close()
        self._fail_active_message_streams(asyncio.CancelledError())
        self._fail_active_tool_calls(asyncio.CancelledError())
        if self._controller is not None:
            await self._controller.close()
        if self._transport is not None:
            await self._transport.close()

    # ------------------------------------------------------------------
    # Delegation to StreamController
    # ------------------------------------------------------------------

    def _register_subscription(self, params: SubscribeParams) -> _Subscription:
        """Allocate a subscription and add it to the controller's registry."""
        if self._controller is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        return self._controller.register_subscription(params)

    def _unregister_subscription(self, subscription_id: int) -> None:
        """Remove a subscription from the controller's registry. No-op if absent."""
        if self._controller is not None:
            self._controller.unregister_subscription(subscription_id)

    def _ensure_fanout_running(self) -> None:
        """Start the controller fan-out task if it is not already running."""
        if self._controller is not None:
            self._controller.ensure_fanout_running()

    async def _reconcile_stream(self, candidate_filter: SubscribeParams) -> None:
        """Ensure the shared SSE covers `candidate_filter` (delegates to controller)."""
        if self._controller is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        await self._controller.reconcile_stream(candidate_filter)

    async def _dedup_iter(self, source: AsyncIterator[Event]) -> AsyncIterator[Event]:
        """Deduplicate events by `event_id` (delegates to controller)."""
        if self._controller is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        async for event in self._controller._dedup_iter(source):
            yield event

    def _activate_root_messages_inbox(self) -> asyncio.Queue[Event | None]:
        """Create the root-scope messages inbox if not already active and return it.

        Called by `_SubgraphsProjection` at scope `()` to capture messages events
        that arrive at namespace `[]` before `thread.messages` has subscribed.
        """
        if self._root_messages_inbox is None:
            self._root_messages_inbox = asyncio.Queue()
        return self._root_messages_inbox

    def _register_active_message_stream(self, stream: AsyncChatModelStream) -> None:
        self._active_message_streams.add(stream)

    def _unregister_active_message_stream(self, stream: AsyncChatModelStream) -> None:
        self._active_message_streams.discard(stream)

    def _fail_active_message_streams(self, err: BaseException) -> None:
        for stream in list(self._active_message_streams):
            stream.fail(err)
        self._active_message_streams.clear()

    def _register_active_tool_call(self, handle: ToolCallHandle) -> None:
        self._active_tool_calls.add(handle)

    def _unregister_active_tool_call(self, handle: ToolCallHandle) -> None:
        self._active_tool_calls.discard(handle)

    def _fail_active_tool_calls(self, err: BaseException) -> None:
        for handle in list(self._active_tool_calls):
            handle._fail(err)
        self._active_tool_calls.clear()

    # Expose controller's shared-stream for tests that inspect it directly.
    @property
    def _shared_stream(self) -> EventStreamHandle | None:
        return self._controller._shared_stream if self._controller is not None else None

    # Expose controller's subscription registry for tests that inspect it directly.
    @property
    def _subscriptions(self) -> dict[int, _Subscription]:
        return self._controller._subscriptions if self._controller is not None else {}

    def subscribe(
        self,
        channels: list[str],
        *,
        namespaces: list[list[str]] | None = None,
        depth: int | None = None,
    ) -> AsyncIterator[Event]:
        """Open a typed subscription against the shared SSE.

        Returns an async iterator that yields raw `Event` dicts matching the
        given filter. Multiple concurrent subscribes share one HTTP connection
        whose union expands or rotates as subscriptions come and go.
        """
        if self._transport is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        params: SubscribeParams = {"channels": list(channels)}
        if namespaces is not None:
            params["namespaces"] = namespaces
        if depth is not None:
            params["depth"] = depth
        return self._subscription_iter(params)

    async def _subscription_iter(
        self, params: SubscribeParams
    ) -> AsyncGenerator[Event, None]:
        sub = self._register_subscription(params)
        try:
            if self._closed:
                return
            await self._reconcile_stream(params)
            self._ensure_fanout_running()
            while True:
                item = await sub.queue.get()
                if item is None:
                    return
                yield item
        finally:
            self._unregister_subscription(sub.id)

    async def _send_command(
        self, method: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Send a protocol command and return the `result` payload.

        Returns `{}` for 202/204 responses (no body). Raises `RuntimeError`
        with the protocol code/message when the server returns an error
        envelope (`{"type": "error", ...}`).
        """
        if self._transport is None:
            raise RuntimeError("AsyncThreadStream not entered — use `async with`.")
        command_id = self._next_command_id
        self._next_command_id += 1
        response = await self._transport.send_command(
            {"id": command_id, "method": method, "params": params}
        )
        if response is None:
            # 202/204 — no body. Caller gets an empty result.
            return {}
        if response.get("type") == "error":
            code = response.get("error", "unknown")
            message = response.get("message", "")
            raise RuntimeError(f"Protocol error [{code}]: {message}")
        meta = response.get("meta")
        if isinstance(meta, dict):
            applied_through_seq = meta.get("applied_through_seq")
            if self._controller is not None:
                self._controller.observe_applied_through_seq(applied_through_seq)
        return response.get("result", {})

    async def _await_run_start_gate(self) -> None:
        """Wait for the current run.start to commit the thread server-side.

        No-op when no run.start is in flight. Re-raises if run.start failed.
        """
        gate = self._run_start_ready
        if gate is None:
            return
        await gate

    def _ensure_lifecycle_watcher_running(self) -> None:
        if self._lifecycle_watcher_task is not None:
            return
        self._lifecycle_watcher_task = asyncio.create_task(
            self._run_lifecycle_watcher()
        )

    def _observe_lifecycle_event(self, event: Event) -> None:
        seq = event.get("seq")
        if isinstance(seq, int) and (
            self._lifecycle_cursor is None or seq > self._lifecycle_cursor
        ):
            self._lifecycle_cursor = seq

    def _lifecycle_stream_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"channels": ["lifecycle", "input"]}
        if self._lifecycle_cursor is not None:
            params["since"] = self._lifecycle_cursor
        return params

    async def _run_lifecycle_watcher(self) -> None:
        """Always-on SSE consuming lifecycle + input channels."""
        if self._transport is None:
            return
        reconnect_attempts = 0
        while not self._closed:
            try:
                handle = self._transport.open_event_stream(
                    self._lifecycle_stream_params()
                )
                self._lifecycle_watcher_handle = handle
                await asyncio.wait_for(handle.ready, timeout=5.0)
                async for event in handle.events:
                    if self._closed:
                        return
                    self._observe_lifecycle_event(event)
                    self._apply_lifecycle_event(event)
                err = await handle.done
                if err is None or isinstance(err, asyncio.CancelledError):
                    return
                reconnect_attempts += 1
                if reconnect_attempts > self._lifecycle_max_reconnect_attempts:
                    raise err
                await asyncio.sleep(0.05)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reconnect_attempts += 1
                if reconnect_attempts <= self._lifecycle_max_reconnect_attempts:
                    await asyncio.sleep(0.05)
                    continue
                run_done = self._run_done
                if run_done is not None and not run_done.done():
                    run_done.set_result(
                        _RunTerminal(
                            status="errored",
                            error=RuntimeError(f"Lifecycle transport failed: {exc}"),
                        )
                    )
                return

    async def _fetch_state(self) -> dict[str, Any]:
        """Fetch the current thread state from the REST endpoint."""
        return await self._http.get(
            f"/threads/{self.thread_id}/state",
            headers=self._headers or None,
        )

    def _state_is_terminal(self, state: dict[str, Any]) -> bool:
        """Return `True` if the thread state has no pending tasks or next nodes."""
        return not state.get("next") and not state.get("tasks")

    def _can_return_existing_state_immediately(self) -> bool:
        """Return `True` if we can try the REST state before waiting on the lifecycle.

        True only when the caller passed an explicit `thread_id` (not a minted
        UUID) and no run has been seen yet, indicating a potential reattach to
        an already-terminal thread.
        """
        return self._explicit_thread_id and not self._run_seen

    async def _wait_for_run_done(self) -> _RunTerminal:
        """Await `_run_done`, raising if the stream was never entered or no run exists.

        Raises:
            RuntimeError: stream not entered, or no run started and no explicit
                thread_id was provided.
        """
        if self._run_done is None:
            raise RuntimeError("AsyncThreadStream not entered — use async with")
        if not self._run_seen and not self._explicit_thread_id:
            raise RuntimeError(
                "thread.output: no run has been started and no explicit thread_id "
                "was provided. Call thread.run.start() first."
            )
        return await self._run_done

    def _apply_lifecycle_event(self, event: Event) -> None:
        """Update `interrupted` / `interrupts` / `_run_done` from a lifecycle or input event."""
        method = event.get("method")
        if method == "input.requested":
            params = event.get("params") or {}
            data = params.get("data") if isinstance(params, dict) else None
            interrupt_id = data.get("interrupt_id") if isinstance(data, dict) else None
            if isinstance(interrupt_id, str):
                payload: InterruptPayload = {
                    "interrupt_id": interrupt_id,
                    "value": data.get("value") if isinstance(data, dict) else None,
                    "namespace": params.get("namespace") or []
                    if isinstance(params, dict)
                    else [],
                }
                self.interrupts.append(payload)
                self.interrupted = True
        elif method == "lifecycle":
            params = event.get("params") or {}
            data = params.get("data") if isinstance(params, dict) else None
            phase = data.get("phase") if isinstance(data, dict) else None
            if phase in ("started", "running"):
                # Mark that we have observed an active run so thread.output
                # knows a run exists (handles reattach without run.start).
                self._run_seen = True
            elif phase in ("completed", "errored"):
                # Why: interrupts describe current-run state. Clear on terminal
                # lifecycle so a subsequent run.respond() can't fire against a
                # stale prior-run interrupt_id.
                self.interrupted = False
                self.interrupts = []
                run_done = self._run_done
                if run_done is not None and not run_done.done():
                    if phase == "errored":
                        error_msg = (
                            data.get("error") if isinstance(data, dict) else None
                        )
                        error = RuntimeError(
                            f"Run errored: {error_msg}" if error_msg else "Run errored"
                        )
                        self._fail_active_message_streams(error)
                        self._fail_active_tool_calls(error)
                        run_done.set_result(_RunTerminal(status="errored", error=error))
                    else:
                        run_done.set_result(_RunTerminal(status="completed"))
