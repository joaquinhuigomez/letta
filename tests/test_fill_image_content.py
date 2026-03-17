"""Tests for fill_image_content_in_messages (issue #3215).

Verifies that image content is correctly injected into OpenAI-format
messages even when list lengths differ due to tool call expansion.
"""

import uuid

import pytest

from letta.llm_api.openai_client import fill_image_content_in_messages
from letta.schemas.letta_message_content import Base64Image, ImageContent, MessageContentType, TextContent
from letta.schemas.message import Message, MessageRole


def _make_user_message_with_image(text: str = "Describe this image.", image_data: str = "abc123") -> Message:
    """Helper to create a user Message with text + image content."""
    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.user,
        content=[
            TextContent(text=text),
            ImageContent(
                source=Base64Image(
                    media_type="image/png",
                    data=image_data,
                )
            ),
        ],
    )


def _make_user_message_text_only(text: str = "Hello") -> Message:
    """Helper to create a text-only user Message."""
    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.user,
        content=[TextContent(text=text)],
    )


def _make_assistant_message(text: str = "Sure") -> Message:
    """Helper to create an assistant Message."""
    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.assistant,
        content=[TextContent(text=text)],
    )


def _make_system_message(text: str = "You are a helpful assistant.") -> Message:
    """Helper to create a system Message."""
    return Message(
        id=f"message-{uuid.uuid4()}",
        role=MessageRole.system,
        content=[TextContent(text=text)],
    )


class TestFillImageContentEqualLengthLists:
    """Tests where openai list and pydantic list have equal lengths (original behavior)."""

    def test_single_user_message_with_image(self):
        pydantic_msgs = [_make_user_message_with_image()]
        openai_msgs = [{"role": "user", "content": "Describe this image. [Image omitted]"}]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        assert len(result) == 1
        assert result[0]["role"] == "user"
        assert isinstance(result[0]["content"], list)
        assert len(result[0]["content"]) == 2
        assert result[0]["content"][0] == {"type": "text", "text": "Describe this image."}
        assert result[0]["content"][1]["type"] == "image_url"
        assert "data:image/png;base64,abc123" in result[0]["content"][1]["image_url"]["url"]

    def test_text_only_message_unchanged(self):
        pydantic_msgs = [_make_user_message_text_only("Hello")]
        openai_msgs = [{"role": "user", "content": "Hello"}]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        assert len(result) == 1
        assert result[0]["content"] == "Hello"

    def test_non_user_messages_unchanged(self):
        pydantic_msgs = [_make_system_message(), _make_assistant_message()]
        openai_msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "assistant", "content": "Sure"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        assert result == openai_msgs


class TestFillImageContentUnequalLengthLists:
    """Tests where lists have different lengths (the bug from issue #3215).

    This is the core scenario: tool calls in conversation history cause
    to_openai_dicts_from_list to produce more dicts than pydantic messages
    (tool returns expand into separate dicts). The old index-based approach
    would silently return the original list with no images injected.
    """

    def test_tool_call_expansion_does_not_drop_images(self):
        """The main regression test for issue #3215."""
        # Pydantic messages: system, user(text), assistant(tool_call), tool_return, user(image)
        pydantic_msgs = [
            _make_system_message(),
            _make_user_message_text_only("What can you do?"),
            _make_assistant_message("Let me check."),
            _make_assistant_message("I can help."),  # simulates tool return message
            _make_user_message_with_image("Describe this image.", "IMGDATA"),
        ]

        # OpenAI dicts: system, user, assistant, tool, tool, user(with placeholder)
        # Note: more items than pydantic_msgs due to tool return expansion
        openai_msgs = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What can you do?"},
            {"role": "assistant", "content": "Let me check."},
            {"role": "tool", "content": "result1", "tool_call_id": "call_1"},
            {"role": "tool", "content": "result2", "tool_call_id": "call_2"},
            {"role": "user", "content": "Describe this image. [Image omitted]"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        # The image user message should have been rewritten
        assert len(result) == 6
        last_msg = result[5]
        assert last_msg["role"] == "user"
        assert isinstance(last_msg["content"], list)
        assert any(part["type"] == "image_url" for part in last_msg["content"])
        assert "data:image/png;base64,IMGDATA" in last_msg["content"][1]["image_url"]["url"]

        # Other messages should be untouched
        assert result[0] == openai_msgs[0]
        assert result[1] == openai_msgs[1]
        assert result[3] == openai_msgs[3]

    def test_multiple_images_with_tool_calls(self):
        """Multiple user messages with images, interspersed with tool calls."""
        pydantic_msgs = [
            _make_user_message_with_image("First image", "IMG1"),
            _make_assistant_message("Processing..."),
            _make_assistant_message("Done"),  # tool return
            _make_user_message_with_image("Second image", "IMG2"),
        ]

        openai_msgs = [
            {"role": "user", "content": "First image [Image omitted]"},
            {"role": "assistant", "content": "Processing..."},
            {"role": "tool", "content": "result", "tool_call_id": "call_1"},
            {"role": "tool", "content": "result2", "tool_call_id": "call_2"},
            {"role": "tool", "content": "result3", "tool_call_id": "call_3"},
            {"role": "user", "content": "Second image [Image omitted]"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        # Both image messages should be rewritten
        first_user = result[0]
        assert isinstance(first_user["content"], list)
        assert any(p["type"] == "image_url" and "IMG1" in p["image_url"]["url"] for p in first_user["content"])

        second_user = result[5]
        assert isinstance(second_user["content"], list)
        assert any(p["type"] == "image_url" and "IMG2" in p["image_url"]["url"] for p in second_user["content"])

    def test_fewer_openai_messages_than_pydantic(self):
        """Handles case where openai list is shorter (filtered messages)."""
        pydantic_msgs = [
            _make_system_message(),
            _make_user_message_text_only("filtered away"),  # might get filtered
            _make_user_message_with_image("Show me", "DATA"),
        ]

        openai_msgs = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Show me [Image omitted]"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        assert len(result) == 2
        assert isinstance(result[1]["content"], list)
        assert any(p["type"] == "image_url" for p in result[1]["content"])


class TestFillImageContentEdgeCases:
    """Edge cases and boundary conditions."""

    def test_empty_lists(self):
        result = fill_image_content_in_messages([], [])
        assert result == []

    def test_no_image_messages(self):
        pydantic_msgs = [_make_system_message(), _make_user_message_text_only()]
        openai_msgs = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Hello"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)
        assert result == openai_msgs

    def test_multiple_images_omitted_placeholder(self):
        """Messages with multiple images use '[N images omitted]' placeholder."""
        msg = Message(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.user,
            content=[
                TextContent(text="Compare these"),
                ImageContent(source=Base64Image(media_type="image/png", data="IMG_A")),
                ImageContent(source=Base64Image(media_type="image/jpeg", data="IMG_B")),
            ],
        )
        pydantic_msgs = [msg]
        openai_msgs = [{"role": "user", "content": "Compare these [2 images omitted]"}]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        assert len(result) == 1
        content = result[0]["content"]
        assert isinstance(content, list)
        assert len(content) == 3  # 1 text + 2 images
        image_parts = [p for p in content if p["type"] == "image_url"]
        assert len(image_parts) == 2
        assert "IMG_A" in image_parts[0]["image_url"]["url"]
        assert "IMG_B" in image_parts[1]["image_url"]["url"]

    def test_image_detail_passed_through(self):
        msg = Message(
            id=f"message-{uuid.uuid4()}",
            role=MessageRole.user,
            content=[
                TextContent(text="Hi"),
                ImageContent(
                    source=Base64Image(
                        media_type="image/png",
                        data="DATA",
                        detail="high",
                    )
                ),
            ],
        )
        openai_msgs = [{"role": "user", "content": "Hi [Image omitted]"}]

        result = fill_image_content_in_messages(openai_msgs, [msg])

        assert result[0]["content"][1]["image_url"]["detail"] == "high"

    def test_user_message_without_placeholder_not_rewritten(self):
        """A user message without a placeholder should not be rewritten even if image messages exist in queue."""
        pydantic_msgs = [
            _make_user_message_text_only("Just text"),
            _make_user_message_with_image("With image", "DATA"),
        ]
        openai_msgs = [
            {"role": "user", "content": "Just text"},
            {"role": "user", "content": "With image [Image omitted]"},
        ]

        result = fill_image_content_in_messages(openai_msgs, pydantic_msgs)

        # First user message: unchanged (no placeholder)
        assert result[0]["content"] == "Just text"
        # Second user message: rewritten with image
        assert isinstance(result[1]["content"], list)
        assert any(p["type"] == "image_url" for p in result[1]["content"])
