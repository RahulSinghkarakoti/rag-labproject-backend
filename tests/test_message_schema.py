from uuid import uuid4

from app.models.message import Message
from app.schemas.thread import MessageResponse


def test_message_response_serializes_assistant_ui_fields():
    message = Message(
        thread_id=uuid4(),
        role="assistant",
        content="Retrieved answer",
        sequence=2,
        status="completed",
        metadata_={"run_id": str(uuid4())},
    )
    message.id = uuid4()

    response = MessageResponse.model_validate(message)

    assert response.role == "assistant"
    assert response.content == "Retrieved answer"
    assert response.metadata["run_id"]


def test_message_create_supports_new_and_edit_payloads():
    from app.schemas.thread import MessageCreate

    # Regular new message
    new_msg = MessageCreate(content="Hello world")
    assert new_msg.content == "Hello world"
    assert new_msg.message_id is None

    # Edited message payload with message_id
    mid = str(uuid4())
    edit_msg = MessageCreate(content="Updated question", message_id=mid)
    assert edit_msg.content == "Updated question"
    assert edit_msg.message_id == mid

    # Retry message payload with no new content
    retry_msg = MessageCreate(message_id=mid)
    assert retry_msg.content is None
    assert retry_msg.message_id == mid


def test_message_response_strips_citations_from_metadata():
    msg_id = uuid4()
    thread_id = uuid4()
    raw_data = {
        "id": msg_id,
        "thread_id": thread_id,
        "parent_message_id": None,
        "role": "assistant",
        "content": "Test content",
        "content_json": None,
        "sequence": 1,
        "status": "completed",
        "metadata": {
            "run_id": "dce755c6-70c5-4167-9341-d60cf8d6bede",
            "created_at": "2026-11-18T15:43:01.910849+00:00",
            "citations": [
                {"name": "01_product_overview.md", "index": 1, "mime_type": "text/markdown"},
                {"name": "01_product_overview.md", "index": 2, "mime_type": "text/markdown"},
            ],
            "context_window": {"limit": 8192, "tokens": 622},
        },
    }

    validated = MessageResponse.model_validate(raw_data)
    assert "citations" not in validated.metadata
    assert validated.metadata["run_id"] == "dce755c6-70c5-4167-9341-d60cf8d6bede"
    assert validated.metadata["context_window"] == {"limit": 8192, "tokens": 622}

    # Also test from ORM Message object with metadata_ attribute
    orm_msg = Message(
        id=msg_id,
        thread_id=thread_id,
        role="assistant",
        content="ORM content",
        sequence=2,
        status="completed",
        metadata_={
            "run_id": "run-123",
            "citations": [{"name": "test.pdf", "index": 1}],
            "created_at": "2026-11-18T15:43:01Z",
        },
    )
    validated_orm = MessageResponse.model_validate(orm_msg)
    assert "citations" not in validated_orm.metadata
    assert validated_orm.metadata["run_id"] == "run-123"


