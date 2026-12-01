import io
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException, UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import settings
from app.core.exception_handlers import (
    app_exception_handler,
    http_exception_handler,
    unhandled_exception_handler,
)
from app.core.exceptions import AppException
from app.core.security import hash_refresh_token
from app.models.audit_log import AuthLog
from app.models.auth import OAuthAccount, RefreshToken
from app.models.message import Message
from app.models.pipeline import Pipeline, PipelineVersion
from app.models.project import Project
from app.models.run import Run, RunStep
from app.models.thread import Thread
from app.models.user import User
from app.schemas.auth import OAuthLoginRequest
from app.schemas.pipeline import PipelineRequest, PipelineVersionRequest
from app.schemas.project import ProjectRequest
from app.services.auth_service import AuthService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.pipeline_service import PipelineService
from app.services.project_service import ProjectService
from app.services.run_service import RunService
from tests.conftest import MockDB, MockResult


# --- ChatService Tests ---
@pytest.mark.anyio
async def test_chat_service_get_thread_not_found():
    db = MockDB(scalar_return=None)
    service = ChatService(db)

    with pytest.raises(HTTPException) as exc_info:
        await service.get_thread(uuid4(), user_id=1)

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Thread not found"


@pytest.mark.anyio
async def test_chat_service_get_pipeline_version_no_pipeline():
    db = MockDB(scalar_return=None)
    service = ChatService(db)
    thread = Thread(id=uuid4(), user_id=1, pipeline_id=None)

    with pytest.raises(HTTPException) as exc_info:
        await service.get_latest_pipeline_version(thread)

    assert exc_info.value.status_code == 400
    assert "no active pipeline" in exc_info.value.detail


@pytest.mark.anyio
async def test_chat_service_sync_pipeline_config_bumps_version():
    pipeline_id = uuid4()
    thread = Thread(
        id=uuid4(),
        user_id=1,
        pipeline_id=pipeline_id,
        metadata_={"temperature": 0.5},
    )
    latest_version = PipelineVersion(
        id=uuid4(),
        version=1,
        config={"temperature": 0.5},
        pipeline_id=pipeline_id,
    )

    db = MockDB(scalar_return=latest_version)
    service = ChatService(db)

    # Change config
    new_config = {"temperature": 0.9}
    await service.sync_thread_pipeline_config(thread, new_config)

    assert len(db.added) == 1
    new_version_obj = db.added[0]
    assert isinstance(new_version_obj, PipelineVersion)
    assert new_version_obj.version == 2
    assert new_version_obj.config == {"temperature": 0.9}
    assert thread.metadata_ == {"temperature": 0.9}


@pytest.mark.anyio
async def test_chat_service_prepare_message_requires_content():
    thread = Thread(id=uuid4(), user_id=1)
    db = MockDB(scalar_return=0)
    service = ChatService(db)

    with pytest.raises(HTTPException) as exc_info:
        await service.prepare_chat_message(thread, content="")

    assert exc_info.value.status_code == 400
    assert "Message content is required" in exc_info.value.detail


@pytest.mark.anyio
async def test_chat_service_edit_message_rejects_assistant_role():
    thread = Thread(id=uuid4(), user_id=1)
    msg_id = uuid4()
    assistant_msg = Message(id=msg_id, thread_id=thread.id, role="assistant", content="AI response")

    db = MockDB(scalar_return=assistant_msg)
    service = ChatService(db)

    with pytest.raises(HTTPException) as exc_info:
        await service.edit_message(thread, msg_id, "New text")

    assert exc_info.value.status_code == 400
    assert "Only user messages can be edited" in exc_info.value.detail


@pytest.mark.anyio
async def test_chat_service_project_threads_and_messages():
    project_id = uuid4()
    thread_id = uuid4()
    user_id = 1

    thread = Thread(id=thread_id, project_id=project_id, user_id=user_id, title="Chat")
    msg = Message(id=uuid4(), thread_id=thread_id, sequence=1, role="user", content="Hi", metadata_={})

    class ChatMockDB:
        async def scalar(self, stmt):
            stmt_str = str(stmt)
            if "projects" in stmt_str:
                return project_id
            if "threads" in stmt_str:
                return thread
            return None

        async def scalars(self, stmt):
            stmt_str = str(stmt)
            if "messages" in stmt_str:
                return MockResult(all_vals=[msg])
            return MockResult(all_vals=[thread])

    db = ChatMockDB()
    service = ChatService(db)

    threads = await service.get_project_threads(project_id, user_id)
    assert len(threads) == 1
    assert threads[0].id == thread_id

    messages = await service.get_thread_messages(thread_id, user_id)
    assert len(messages) == 1
    assert messages[0].content == "Hi"


# --- DocumentService Tests ---
@pytest.mark.anyio
async def test_document_service_calculate_checksum():
    content = b"Hello world testing document checksum"
    file_obj = UploadFile(filename="test.txt", file=io.BytesIO(content))

    checksum = await DocumentService.calculate_checksum(file_obj)
    import hashlib
    expected = hashlib.sha256(content).hexdigest()
    assert checksum == expected


@pytest.mark.anyio
async def test_document_service_verify_kb_ownership_not_found():
    db = MockDB(scalar_return=None)
    service = DocumentService(db)

    with pytest.raises(HTTPException) as exc_info:
        await service.verify_kb_ownership(uuid4(), uuid4(), user_id=1)

    assert exc_info.value.status_code == 404
    assert "Knowledge base or project not found" in exc_info.value.detail


# --- ProjectService Tests ---
@pytest.mark.anyio
async def test_project_service_crud():
    project_id = uuid4()
    user_id = 1
    project = Project(id=project_id, user_id=user_id, name="Test", description="Desc")

    db = MockDB(execute_return=MockResult(one=project, all_vals=[project]))
    service = ProjectService(db)

    # get_projects
    projects = await service.get_projects(user_id=user_id)
    assert len(projects) == 1
    assert projects[0].id == project_id

    # get_project
    p = await service.get_project(project_id, user_id)
    assert p.id == project_id

    # create_project
    new_p = await service.create_project(user_id, ProjectRequest(name="New", description="New Desc"))
    assert new_p.name == "New"
    assert db.committed is True

    # update_project
    updated_p = await service.update_project(project_id, user_id, ProjectRequest(name="Updated"))
    assert updated_p.name == "Updated"

    # delete_project
    await service.delete_project(project_id, user_id)
    assert len(db.deleted) == 1


@pytest.mark.anyio
async def test_project_service_not_found():
    db = MockDB(execute_return=MockResult(one=None))
    service = ProjectService(db)
    with pytest.raises(HTTPException) as exc_info:
        await service.get_project(uuid4(), user_id=1)
    assert exc_info.value.status_code == 404


# --- PipelineService Tests ---
@pytest.mark.anyio
async def test_pipeline_service_crud():
    project_id = uuid4()
    pipeline_id = uuid4()
    version_id = uuid4()
    user_id = 1

    project = Project(id=project_id, user_id=user_id, name="Proj")
    pipeline = Pipeline(id=pipeline_id, project_id=project_id, user_id=user_id, name="Pipe")
    version = PipelineVersion(id=version_id, pipeline_id=pipeline_id, version=1, config={})

    db = MockDB(
        scalar_return=version,
        execute_return=MockResult(one=pipeline, all_vals=[pipeline]),
    )
    service = PipelineService(db)

    # get_project_pipelines
    pipes = await service.get_project_pipelines(project_id, user_id)
    assert len(pipes) == 1

    # create_pipeline
    new_pipe = await service.create_pipeline(project_id, user_id, PipelineRequest(name="P2"))
    assert new_pipe.name == "P2"

    # get_pipeline
    db.scalar_return = pipeline
    p = await service.get_pipeline(pipeline_id, user_id)
    assert p.id == pipeline_id

    # create_pipeline_version
    db.scalar_return = version
    new_v = await service.create_pipeline_version(pipeline_id, user_id, PipelineVersionRequest(config={"k": "v"}))
    assert new_v.version == 2
    assert new_v.config == {"k": "v"}


@pytest.mark.anyio
async def test_pipeline_service_prune_versions():
    project_id = uuid4()
    pipeline_id = uuid4()
    v1_id = uuid4()
    v2_id = uuid4()
    user_id = 1

    pipeline = Pipeline(id=pipeline_id, project_id=project_id, user_id=user_id, name="Pipe")
    v1 = PipelineVersion(id=v1_id, pipeline_id=pipeline_id, version=1, config={})

    call_count = {"scalar": 0}

    def scalar_mock(stmt):
        call_count["scalar"] += 1
        if call_count["scalar"] == 1:
            return pipeline
        elif call_count["scalar"] == 2:
            return v2_id
        return [v1]

    db = MockDB(scalar_return=scalar_mock)
    service = PipelineService(db)

    res = await service.prune_pipeline_versions(pipeline_id, user_id)
    assert res["deleted_count"] == 1
    assert res["deleted_version_ids"] == [v1_id]
    assert v1 in db.deleted
    assert db.committed is True


# --- RunService Tests ---
@pytest.mark.anyio
async def test_run_service_get_and_cancel():
    run_id = uuid4()
    user_id = 1
    step = RunStep(id=uuid4(), run_id=run_id, sequence=1, step_type="retrieval", status="completed")
    run = Run(
        id=run_id,
        thread_id=uuid4(),
        status="running",
        steps=[step],
        output_message_id=uuid4(),
    )
    msg = Message(id=run.output_message_id, thread_id=run.thread_id, role="assistant", content="Partial")

    def scalar_router(stmt):
        stmt_str = str(stmt)
        if "messages" in stmt_str:
            return msg
        return run

    db = MockDB(scalar_return=scalar_router)
    service = RunService(db)

    retrieved_run = await service.get_run_with_steps(run_id, user_id)
    assert retrieved_run.id == run_id
    assert len(retrieved_run.steps) == 1

    cancelled_run = await service.cancel_run(run_id, user_id)
    assert cancelled_run.status == "cancelled"
    assert db.committed is True
    assert msg.status == "cancelled"
    assert "[User interrupted this response]" in msg.content


# --- AuthService and AuthLog Tests ---
@pytest.mark.anyio
async def test_auth_service_logs_oauth_and_tokens():
    now = datetime.now(UTC)
    user = User(
        id=1,
        email="test@example.com",
        name="Test User",
        is_active=True,
        is_verified=True,
        created_at=now,
        updated_at=now,
    )
    oauth = OAuthAccount(id=1, user_id=1, provider="google", provider_user_id="g123")

    class AuthMockDB(MockDB):
        async def execute(self, stmt):
            stmt_str = str(stmt)
            if "oauth_accounts" in stmt_str:
                return MockResult(one=oauth)
            if "users" in stmt_str:
                return MockResult(one=user)
            return MockResult(one=None)

    db = AuthMockDB()
    service = AuthService(db)

    # 1. OAuth login existing user
    settings.NEXTAUTH_INTERNAL_SECRET = "testsecret"
    res = await service.oauth_login(
        data=OAuthLoginRequest(
            provider="google",
            provider_user_id="g123",
            email="test@example.com",
            name="Test User",
        ),
        internal_auth="testsecret",
        ip_address="127.0.0.1",
        user_agent="pytest-agent",
    )
    assert res.access_token is not None
    logs = [obj for obj in db.added if isinstance(obj, AuthLog)]
    assert len(logs) == 1
    assert logs[0].event == "oauth_login"
    assert logs[0].user_id == 1
    assert logs[0].ip_address == "127.0.0.1"
    assert logs[0].user_agent == "pytest-agent"

    # 2. Token refresh logs
    token_str = "refresh-token-xyz"
    stored_rt = RefreshToken(
        id=1,
        user_id=1,
        token_hash=hash_refresh_token(token_str),
        expires_at=datetime.now(UTC) + timedelta(days=7),
    )

    class RefreshMockDB(MockDB):
        async def execute(self, stmt):
            stmt_str = str(stmt)
            if "refresh_tokens" in stmt_str:
                return MockResult(one=stored_rt)
            if "users" in stmt_str:
                return MockResult(one=user)
            return MockResult(one=None)

    r_db = RefreshMockDB()
    r_service = AuthService(r_db)
    r_res = await r_service.refresh_access_token(
        refresh_token=token_str,
        ip_address="192.168.1.1",
        user_agent="mobile-app",
    )
    assert r_res.access_token is not None
    r_logs = [obj for obj in r_db.added if isinstance(obj, AuthLog)]
    assert len(r_logs) == 1
    assert r_logs[0].event == "token_refresh"
    assert r_logs[0].ip_address == "192.168.1.1"

    # 3. Logout logs
    l_db = RefreshMockDB()
    l_service = AuthService(l_db)
    await l_service.logout(
        refresh_token=token_str,
        ip_address="192.168.1.1",
        user_agent="mobile-app",
    )
    l_logs = [obj for obj in l_db.added if isinstance(obj, AuthLog)]
    assert len(l_logs) == 1
    assert l_logs[0].event == "logout"
    assert l_logs[0].user_id == 1


# --- APIError and Exception Handlers Tests ---
@pytest.mark.anyio
async def test_exception_handlers_use_apierror_response():
    req = SimpleNamespace()

    # 1. StarletteHTTPException handler
    http_exc = StarletteHTTPException(status_code=404, detail="Resource not found")
    res = await http_exception_handler(req, http_exc)
    assert res.status_code == 404
    data = json.loads(res.body.decode())
    assert data["success"] is False
    assert data["message"] == "Resource not found"
    assert data["error"]["code"] == "NOT_FOUND"

    # 2. AppException handler
    app_exc = AppException("Custom failed", status_code=400, code="CUSTOM_CODE", details={"hint": "retry"})
    res2 = await app_exception_handler(req, app_exc)
    assert res2.status_code == 400
    data2 = json.loads(res2.body.decode())
    assert data2["success"] is False
    assert data2["message"] == "Custom failed"
    assert data2["error"]["code"] == "CUSTOM_CODE"
    assert data2["error"]["details"] == {"hint": "retry"}

    # 3. Unhandled Exception handler
    res3 = await unhandled_exception_handler(req, Exception("Crash"))
    assert res3.status_code == 500
    data3 = json.loads(res3.body.decode())
    assert data3["success"] is False
    assert data3["message"] == "An unexpected error occurred."
    assert data3["error"]["code"] == "INTERNAL_SERVER_ERROR"
