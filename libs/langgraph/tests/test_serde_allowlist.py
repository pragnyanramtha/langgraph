from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, Literal, NewType, Optional, Union

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.base import CipherProtocol
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pydantic import BaseModel
from typing_extensions import NotRequired, Required, TypedDict

from langgraph._internal._serde import (
    checkpointer_needs_allowlist,
    collect_allowlist_from_schemas,
    curated_core_allowlist,
)
from langgraph.func import entrypoint
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt


class Color(Enum):
    RED = "red"
    BLUE = "blue"


@dataclass
class InnerDataclass:
    value: int


class InnerModel(BaseModel):
    name: str


class FrameworkInterrupt(BaseModel):
    some_value: str


class UserModel(BaseModel):
    value: int
    label: str


class AgentState(TypedDict):
    payload: UserModel | None


class _PassthroughCipher(CipherProtocol):
    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return "passthrough", plaintext

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        assert ciphername == "passthrough"
        return ciphertext


@dataclass
class Node:
    value: int
    child: Node | None = None


if TYPE_CHECKING:

    class MissingType:
        pass


@dataclass
class MissingRefDataclass:
    payload: MissingType


class Payload(TypedDict):
    item: InnerDataclass
    maybe: NotRequired[InnerModel]
    required: Required[str]


@dataclass
class NestedDataclass:
    inner: InnerDataclass
    items: list[InnerModel]
    mapping: dict[str, InnerDataclass]
    optional: InnerModel | None
    union: InnerDataclass | InnerModel
    queue: deque[InnerDataclass]
    frozen: frozenset[InnerModel]


AnnotatedList = Annotated[list[InnerDataclass], "meta"]
UserId = NewType("UserId", int)


class DummyChannel:
    @property
    def ValueType(self) -> type[InnerDataclass]:
        return InnerDataclass

    @property
    def UpdateType(self) -> type[InnerModel]:
        return InnerModel


def test_curated_core_allowlist_includes_messages() -> None:
    try:
        from langchain_core.messages import BaseMessage
    except Exception:
        pytest.skip("langchain_core not available")
    allowlist = curated_core_allowlist()
    assert (BaseMessage.__module__, BaseMessage.__name__) in allowlist


def test_collect_allowlist_basic_models() -> None:
    allowlist = collect_allowlist_from_schemas(
        schemas=[InnerDataclass, InnerModel, Color]
    )
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist
    assert (Color.__module__, Color.__name__) in allowlist


def test_collect_allowlist_nested_containers() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[NestedDataclass])
    assert (NestedDataclass.__module__, NestedDataclass.__name__) in allowlist
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_annotated_and_union() -> None:
    allowlist = collect_allowlist_from_schemas(
        schemas=[AnnotatedList, InnerModel | None, InnerDataclass | None]
    )
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_literal_and_any() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Any, Literal["a"]])
    assert allowlist == set()


def test_collect_allowlist_typeddict_fields_only() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Payload])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist
    assert (Payload.__module__, Payload.__name__) not in allowlist


def test_collect_allowlist_forward_refs() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[Node])
    assert (Node.__module__, Node.__name__) in allowlist


def test_collect_allowlist_missing_forward_ref() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[MissingRefDataclass])
    assert allowlist == {(MissingRefDataclass.__module__, MissingRefDataclass.__name__)}


def test_collect_allowlist_newtype_supertype() -> None:
    allowlist = collect_allowlist_from_schemas(schemas=[UserId])
    assert allowlist == set()


def test_collect_allowlist_channels() -> None:
    channels = {"a": DummyChannel(), "b": DummyChannel()}
    allowlist = collect_allowlist_from_schemas(channels=channels)
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_pep604_union() -> None:
    schema = InnerDataclass | InnerModel
    allowlist = collect_allowlist_from_schemas(schemas=[schema])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_collect_allowlist_typing_union_optional() -> None:
    typing_optional = Optional[InnerDataclass]  # noqa: UP045
    typing_union = Union[InnerDataclass, InnerModel]  # noqa: UP007
    allowlist = collect_allowlist_from_schemas(schemas=[typing_optional, typing_union])
    assert (InnerDataclass.__module__, InnerDataclass.__name__) in allowlist
    assert (InnerModel.__module__, InnerModel.__name__) in allowlist


def test_permissive_msgpack_allowlist_does_not_need_schema_merge() -> None:
    checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=True))

    assert not checkpointer_needs_allowlist(checkpointer)


def _build_interrupt_graph() -> StateGraph:
    def populate_payload(state: AgentState) -> AgentState:
        return {"payload": UserModel(value=100, label="test_label")}

    def suspend_and_read_label(state: AgentState) -> AgentState:
        interrupt(FrameworkInterrupt(some_value="waiting"))
        assert state["payload"] is not None
        return {
            "payload": UserModel(
                value=state["payload"].value,
                label=state["payload"].label,
            )
        }

    builder = StateGraph(AgentState)
    builder.add_node("populate", populate_payload)
    builder.add_node("suspend_and_read_label", suspend_and_read_label)
    builder.set_entry_point("populate")
    builder.add_edge("populate", "suspend_and_read_label")
    builder.add_edge("suspend_and_read_label", END)
    return builder


@pytest.mark.anyio
async def test_explicit_msgpack_allowlist_preserves_state_model_on_resume() -> None:
    checkpointer = InMemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=[FrameworkInterrupt])
    )
    assert checkpointer_needs_allowlist(checkpointer)

    graph = _build_interrupt_graph().compile(checkpointer=checkpointer)
    assert graph.checkpointer is not checkpointer
    assert checkpointer.serde._allowed_msgpack_modules == {
        (FrameworkInterrupt.__module__, FrameworkInterrupt.__name__)
    }
    assert (
        FrameworkInterrupt.__module__,
        FrameworkInterrupt.__name__,
    ) in graph.checkpointer.serde._allowed_msgpack_modules
    assert (
        UserModel.__module__,
        UserModel.__name__,
    ) in graph.checkpointer.serde._allowed_msgpack_modules

    config = {"configurable": {"thread_id": "explicit-allowlist"}}
    await graph.ainvoke({"payload": None}, config=config)

    result = await graph.ainvoke(Command(resume="done"), config=config)

    assert result == {"payload": UserModel(value=100, label="test_label")}


@pytest.mark.anyio
async def test_encrypted_msgpack_allowlist_preserves_state_model_on_resume() -> None:
    checkpointer = InMemorySaver(
        serde=EncryptedSerializer(
            _PassthroughCipher(),
            JsonPlusSerializer(allowed_msgpack_modules=[FrameworkInterrupt]),
        )
    )
    assert checkpointer_needs_allowlist(checkpointer)

    graph = _build_interrupt_graph().compile(checkpointer=checkpointer)
    assert graph.checkpointer is not checkpointer
    assert (
        UserModel.__module__,
        UserModel.__name__,
    ) in graph.checkpointer.serde.serde._allowed_msgpack_modules

    config = {"configurable": {"thread_id": "encrypted-allowlist"}}
    await graph.ainvoke({"payload": None}, config=config)

    result = await graph.ainvoke(Command(resume="done"), config=config)

    assert result == {"payload": UserModel(value=100, label="test_label")}


def test_entrypoint_msgpack_allowlist_preserves_save_model() -> None:
    previous_values: list[UserModel | None] = []
    checkpointer = InMemorySaver(
        serde=JsonPlusSerializer(allowed_msgpack_modules=[FrameworkInterrupt])
    )

    @entrypoint(checkpointer=checkpointer)
    def remember(
        value: int, *, previous: UserModel | None
    ) -> entrypoint.final[str, UserModel]:
        previous_values.append(previous)
        return entrypoint.final(
            value=f"value-{value}",
            save=UserModel(value=value, label=f"label-{value}"),
        )

    assert remember.checkpointer is not checkpointer
    assert (
        UserModel.__module__,
        UserModel.__name__,
    ) in remember.checkpointer.serde._allowed_msgpack_modules

    config = {"configurable": {"thread_id": "entrypoint-allowlist"}}
    assert remember.invoke(1, config) == "value-1"
    assert remember.invoke(2, config) == "value-2"

    assert previous_values == [None, UserModel(value=1, label="label-1")]
