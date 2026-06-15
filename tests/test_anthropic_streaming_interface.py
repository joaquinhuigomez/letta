"""Unit tests for AnthropicStreamingInterface inner-thoughts completion logic."""

from letta.interfaces.anthropic_streaming_interface import AnthropicStreamingInterface
from letta.local_llm.constants import INNER_THOUGHTS_KWARG


def _interface(put_inner_thoughts_in_kwarg: bool = True) -> AnthropicStreamingInterface:
    return AnthropicStreamingInterface(put_inner_thoughts_in_kwarg=put_inner_thoughts_in_kwarg)


def test_zero_argument_tool_completes_when_object_closed():
    """A zero-argument tool streams only the inner-thoughts kwarg; once the JSON
    object is closed it must be considered complete (regression test for #3371)."""
    iface = _interface()
    args = f'{{"{INNER_THOUGHTS_KWARG}": "all done"}}'
    assert iface._check_inner_thoughts_complete(args) is True


def test_inner_thoughts_not_complete_while_value_streaming():
    """A partial value (object not yet closed) is not complete, so a multi-argument
    tool's reasoning is never truncated mid-stream."""
    iface = _interface()
    args = f'{{"{INNER_THOUGHTS_KWARG}": "still typ'
    assert iface._check_inner_thoughts_complete(args) is False


def test_multi_argument_tool_complete_when_next_key_present():
    """Existing behavior: once another kwarg appears, inner thoughts are complete."""
    iface = _interface()
    args = f'{{"{INNER_THOUGHTS_KWARG}": "x", "foo": 1}}'
    assert iface._check_inner_thoughts_complete(args) is True


def test_complete_without_inner_thoughts_kwarg_is_incomplete():
    iface = _interface()
    assert iface._check_inner_thoughts_complete('{"foo": 1}') is False


def test_returns_true_when_not_putting_inner_thoughts_in_kwarg():
    iface = _interface(put_inner_thoughts_in_kwarg=False)
    assert iface._check_inner_thoughts_complete('{"foo": 1}') is True
