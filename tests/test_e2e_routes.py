"""End-to-End (E2E) API Route Integration Tests.

Validates all HTTP routes in the application through FastAPI's TestClient:
- Health and System endpoints (/, /health, /db-check)
- Authentication endpoints (/api/v1/auth/*)
- Projects CRUD (/api/v1/projects/*)
- Knowledge Bases CRUD, stats, reindex (/api/v1/projects/{p_id}/knowledge-bases/*)
- Documents CRUD, upload, chunks, reprocess (/api/v1/projects/{p_id}/knowledge-bases/{kb_id}/documents/*)
- Threads CRUD, messages, retry, edit, pipeline (/api/v1/projects/{p_id}/threads/*, /api/v1/threads/*)
- Pipelines and Versions CRUD, prune (/api/v1/pipelines/*, /api/v1/pipeline-versions/*)
- Runs details, steps, message steps, cancel (/api/v1/runs/*, /api/v1/messages/*)
- SSE stream and notification (/api/v1/sse/*)
"""

import os

# Prevent heavy ML model preloading in route integration tests
os.environ["PRELOAD_ALL_MODELS"] = "false"
os.environ["PRELOAD_EMBEDDING_MODELS"] = "none"
os.environ["PRELOAD_RERANKING_MODELS"] = "none"

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.core.dependencies import get_current_user
from app.database.database import get_db
from app.main import app
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.models.message import Message
from app.models.pipeline import Pipeline, PipelineVersion
from app.models.project import Project
from app.models.run import Run, RunStep
from app.models.thread import Thread
from app.models.user import User


class FakeResult:
    """Mock database query execution result."""

    def __init__(self, one=None, all_vals=None, scalar_val=None):
        self._one = one
        self._all_vals = all_vals or []
        self._scalar = scalar_val if scalar_val is not None else one

    def scalar_one_or_none(self):
        return self._one

    def scalar_one(self):
        return self._scalar

    def scalar(self):
        return self._scalar

    def scalars(self):
        return self

    def all(self):
        return self._all_vals

    def first(self):
        return self._one or (self._all_vals[0] if self._all_vals else None)


class FakeAsyncSession:
    """Mock SQLAlchemy AsyncSession for E2E route testing."""

    def __init__(self, execute_handler=None, scalar_handler=None):
        self.execute_handler = execute_handler
        self.scalar_handler = scalar_handler
        self.added = []
        self.deleted = []

    async def execute(self, stmt, *args, **kwargs):
        if callable(self.execute_handler):
            res = self.execute_handler(stmt)
            if hasattr(res, "__await__"):
                return await res
            return res
        return FakeResult()

    async def scalar(self, stmt, *args, **kwargs):
        if callable(self.scalar_handler):
            return self.scalar_handler(stmt)
        return None

    async def scalars(self, stmt, *args, **kwargs):
        if callable(self.scalar_handler):
            vals = self.scalar_handler(stmt)
            return FakeResult(all_vals=vals if isinstance(vals, list) else [])
        return FakeResult()

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        pass

    async def commit(self):
        pass

    async def rollback(self):
        pass

    async def refresh(self, obj):
        pass

    async def delete(self, obj):
        self.deleted.append(obj)


@pytest.fixture
def mock_user():
    return User(
        id=1,
        email="test@example.com",
        name="Test User",
        avatar_url=None,
        is_active=True,
        is_verified=True,
        created_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def test_client(mock_user):
    fake_db = FakeAsyncSession()

    async def override_get_db():
        yield fake_db

    async def override_get_current_user():
        return mock_user

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = override_get_current_user

    with TestClient(app) as client:
        yield client, fake_db

    app.dependency_overrides.clear()


# =====================================================================
# 1. Health & System Routes
# =====================================================================

def test_e2e_root_endpoint(test_client):
    client, _ = test_client
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "RAG API is running"}


def test_e2e_health_endpoint(test_client):
    client, _ = test_client
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["status"] == "ok"


def test_e2e_db_check_endpoint(test_client):
    client, fake_db = test_client

    def mock_execute(stmt):
        return FakeResult(scalar_val="test_rag_db")

    fake_db.execute_handler = mock_execute
    response = client.get("/db-check")
    assert response.status_code == 200
    assert response.json()["status"] == "connected"
    assert response.json()["database"] == "test_rag_db"


# =====================================================================
# 2. Authentication Routes
# =====================================================================

def test_e2e_auth_me(test_client, mock_user):
    client, _ = test_client
    response = client.get("/api/v1/auth/me")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["data"]["email"] == mock_user.email


def test_e2e_auth_oauth_login(test_client):
    client, fake_db = test_client

    with patch("app.services.auth_service.AuthService.oauth_login") as mock_login:
        mock_login.return_value = {
            "access_token": "fake_access_token",
            "refresh_token": "fake_refresh_token",
            "token_type": "bearer",
            "user": {
                "id": 1,
                "email": "user@example.com",
                "name": "User",
                "avatar_url": None,
                "is_active": True,
                "is_verified": True,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        payload = {
            "provider": "google",
            "provider_user_id": "google_12345",
            "email": "user@example.com",
            "name": "User",
        }
        response = client.post("/api/v1/auth/oauth", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["data"]["access_token"] == "fake_access_token"


def test_e2e_auth_refresh(test_client):
    client, fake_db = test_client

    with patch("app.services.auth_service.AuthService.refresh_access_token") as mock_refresh:
        mock_refresh.return_value = {
            "access_token": "new_access_token",
            "refresh_token": "new_refresh_token",
            "token_type": "bearer",
            "user": {
                "id": 1,
                "email": "user@example.com",
                "name": "User",
                "avatar_url": None,
                "is_active": True,
                "is_verified": True,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        response = client.post(
            "/api/v1/auth/refresh",
            json={"refresh_token": "valid_refresh_token"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["data"]["access_token"] == "new_access_token"


def test_e2e_auth_logout(test_client):
    client, fake_db = test_client

    with patch("app.services.auth_service.AuthService.logout") as mock_logout:
        mock_logout.return_value = None

        response = client.post(
            "/api/v1/auth/logout",
            json={"refresh_token": "some_refresh_token"},
        )
        assert response.status_code == 200
        assert response.json()["message"] == "Logged out successfully"


# =====================================================================
# 3. Project Routes
# =====================================================================

def test_e2e_projects_lifecycle(test_client):
    client, fake_db = test_client
    project_id = uuid4()
    project = Project(
        id=project_id,
        user_id=1,
        name="Test Project",
        description="Integration Testing",
    )

    # 1. Create project
    with patch("app.services.project_service.ProjectService.create_project") as mock_create:
        mock_create.return_value = project
        resp = client.post(
            "/api/v1/projects",
            json={"name": "Test Project", "description": "Integration Testing"},
        )
        assert resp.status_code == 201
        assert resp.json()["data"]["name"] == "Test Project"

    # 2. List projects
    with patch("app.services.project_service.ProjectService.get_projects") as mock_list:
        mock_list.return_value = [project]
        resp = client.get("/api/v1/projects")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 3. Get single project
    with patch("app.services.project_service.ProjectService.get_project") as mock_get:
        mock_get.return_value = project
        resp = client.get(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(project_id)

    # 4. Update project
    with patch("app.services.project_service.ProjectService.update_project") as mock_update:
        updated_proj = Project(
            id=project_id,
            user_id=1,
            name="Updated Name",
            description="Integration Testing",
        )
        mock_update.return_value = updated_proj
        resp = client.patch(
            f"/api/v1/projects/{project_id}",
            json={"name": "Updated Name"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["name"] == "Updated Name"

    # 5. Delete project
    with patch("app.services.project_service.ProjectService.delete_project") as mock_del:
        mock_del.return_value = None
        resp = client.delete(f"/api/v1/projects/{project_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True


# =====================================================================
# 4. Knowledge Base Routes
# =====================================================================

def test_e2e_knowledge_base_lifecycle(test_client):
    client, _ = test_client
    project_id = uuid4()
    kb_id = uuid4()

    fake_kb_data = {
        "id": kb_id,
        "project_id": project_id,
        "name": "Docs KB",
        "description": "KB Description",
        "chunking_config": {"strategy": "recursive", "chunk_size": 1000, "chunk_overlap": 200},
        "embedding_config": {"provider": "huggingface", "model": "all-MiniLM-L6-v2", "dimension": 384},
        "indexing_config": {"vector_store": "pgvector", "similarity_metric": "cosine"},
        "metadata_": {},
        "document_count": 0,
        "total_chunks": 0,
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }

    # 1. Create KB
    with patch("app.services.knowledge_base_service.KnowledgeBaseService.create_knowledge_base") as mock_create:
        mock_create.return_value = fake_kb_data
        resp = client.post(
            f"/api/v1/projects/{project_id}/knowledge-bases",
            json={
                "name": "Docs KB",
                "description": "KB Description",
                "chunking_config": {"strategy": "recursive", "chunk_size": 1000, "chunk_overlap": 200},
                "embedding_config": {"provider": "huggingface", "model": "all-MiniLM-L6-v2", "dimension": 384},
                "indexing_config": {"vector_store": "pgvector", "similarity_metric": "cosine"},
            },
        )
        assert resp.status_code == 201
        assert resp.json()["data"]["name"] == "Docs KB"

    # 2. List KBs
    with patch("app.services.knowledge_base_service.KnowledgeBaseService.get_project_knowledge_bases") as mock_list:
        mock_list.return_value = [fake_kb_data]
        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 3. Get single KB
    with patch("app.services.knowledge_base_service.KnowledgeBaseService.get_knowledge_base") as mock_get:
        mock_get.return_value = fake_kb_data
        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(kb_id)

    # 4. Update KB
    with patch("app.services.knowledge_base_service.KnowledgeBaseService.update_knowledge_base") as mock_update:
        updated = dict(fake_kb_data, name="Updated KB")
        mock_update.return_value = updated
        resp = client.patch(
            f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}",
            json={"name": "Updated KB"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["name"] == "Updated KB"

    # 5. Delete KB
    with patch("app.services.knowledge_base_service.KnowledgeBaseService.delete_knowledge_base") as mock_del:
        mock_del.return_value = None
        resp = client.delete(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True

    # 6. KB Stats
    with patch("app.services.document_service.DocumentService.get_kb_stats") as mock_stats:
        mock_stats.return_value = {
            "knowledge_base_id": kb_id,
            "total_documents": 5,
            "total_chunks": 50,
            "total_tokens": 1000,
            "storage_size_bytes": 10240,
            "status_counts": {"completed": 5},
        }
        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/stats")
        assert resp.status_code == 200
        assert resp.json()["data"]["total_documents"] == 5

    # 7. KB Reindex
    with patch("app.services.document_service.DocumentService.reindex_knowledge_base") as mock_reindex:
        mock_reindex.return_value = {"queued_count": 5, "total_documents": 5}
        resp = client.post(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/reindex")
        assert resp.status_code == 200
        assert resp.json()["data"]["queued_count"] == 5


# =====================================================================
# 5. Document Routes
# =====================================================================

def test_e2e_document_lifecycle(test_client):
    client, _ = test_client
    project_id = uuid4()
    kb_id = uuid4()
    doc_id = uuid4()

    fake_doc = Document(
        id=doc_id,
        knowledge_base_id=kb_id,
        name="test_doc.txt",
        mime_type="text/plain",
        storage_path="uploads/test_doc.txt",
        size_bytes=1024,
        status="completed",
    )

    # 1. List documents
    with patch("app.services.document_service.DocumentService.get_documents") as mock_list:
        mock_list.return_value = [fake_doc]
        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/documents")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 2. Get single document
    with patch("app.services.document_service.DocumentService.get_document") as mock_get:
        mock_get.return_value = fake_doc
        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(doc_id)

    # 3. Upload file
    with patch("app.services.document_service.DocumentService.process_uploads") as mock_upload:
        mock_upload.return_value = [fake_doc]
        resp = client.post(
            f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/upload-files",
            files=[("files", ("test_doc.txt", b"sample content", "text/plain"))],
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["total"] == 1

    # 4. Get document chunks
    with patch("app.services.document_service.DocumentService.get_document_chunks") as mock_chunks:
        chunk_obj = {
            "id": uuid4(),
            "document_id": doc_id,
            "chunk_index": 0,
            "content": "Sample chunk content",
            "token_count": 10,
            "page_number": 1,
            "section": None,
            "embedding_model": None,
            "embedding_dimension": None,
        }
        mock_chunks.return_value = ([chunk_obj], 1)

        resp = client.get(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/documents/{doc_id}/chunks")
        assert resp.status_code == 200
        assert resp.json()["data"]["total"] == 1
        assert len(resp.json()["data"]["items"]) == 1

    # 5. Reprocess document
    with patch("app.services.document_service.DocumentService.reprocess_document") as mock_reprocess:
        mock_reprocess.return_value = fake_doc
        resp = client.post(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/documents/{doc_id}/reprocess")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(doc_id)

    # 6. Delete document
    with patch("app.services.document_service.DocumentService.delete_document") as mock_del:
        mock_del.return_value = None
        resp = client.delete(f"/api/v1/projects/{project_id}/knowledge-bases/{kb_id}/documents/{doc_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True


# =====================================================================
# 6. Threads and Chat Routes
# =====================================================================

def test_e2e_threads_and_chat_lifecycle(test_client):
    client, _ = test_client
    project_id = uuid4()
    thread_id = uuid4()
    message_id = uuid4()

    now = datetime.now(timezone.utc)
    fake_thread = Thread(
        id=thread_id,
        project_id=project_id,
        user_id=1,
        title="Test Thread",
        status="active",
        metadata={},
        created_at=now,
        updated_at=now,
    )

    fake_message = Message(
        id=message_id,
        thread_id=thread_id,
        role="user",
        content="Hello RAG",
        sequence=1,
        status="completed",
    )
    fake_message.metadata_ = {}

    # 1. Create thread
    with patch("app.services.chat_service.ChatService.create_thread") as mock_create:
        mock_create.return_value = fake_thread
        resp = client.post(
            f"/api/v1/projects/{project_id}/threads",
            json={"title": "Test Thread", "knowledge_base_ids": []},
        )
        assert resp.status_code == 201
        assert resp.json()["data"]["title"] == "Test Thread"

    # 2. List threads
    with patch("app.services.chat_service.ChatService.get_project_threads") as mock_list:
        mock_list.return_value = [fake_thread]
        resp = client.get(f"/api/v1/projects/{project_id}/threads")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 3. Get single thread
    with patch("app.services.chat_service.ChatService.get_thread") as mock_get:
        mock_get.return_value = fake_thread
        resp = client.get(f"/api/v1/threads/{thread_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(thread_id)

    # 4. Update thread
    with patch("app.services.chat_service.ChatService.update_thread") as mock_update:
        updated = Thread(
            id=thread_id,
            project_id=project_id,
            user_id=1,
            title="Updated Title",
            status="active",
            metadata={},
            created_at=now,
            updated_at=now,
        )
        mock_update.return_value = updated
        resp = client.patch(
            f"/api/v1/threads/{thread_id}",
            json={"title": "Updated Title"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["title"] == "Updated Title"

    # 5. Latest pipeline version
    with patch("app.services.chat_service.ChatService.get_thread") as mock_get, \
         patch("app.services.chat_service.ChatService.get_latest_pipeline_version") as mock_p_ver:
        mock_get.return_value = fake_thread
        fake_pv = PipelineVersion(
            id=uuid4(),
            pipeline_id=uuid4(),
            version=1,
            config={"nodes": []},
        )
        mock_p_ver.return_value = fake_pv
        resp = client.get(f"/api/v1/threads/{thread_id}/pipeline/latest")
        assert resp.status_code == 200
        assert resp.json()["data"]["version"] == 1

    # 6. Thread messages
    with patch("app.services.chat_service.ChatService.get_thread_messages") as mock_msgs:
        mock_msgs.return_value = [fake_message]
        resp = client.get(f"/api/v1/threads/{thread_id}/messages")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 7. Post message (triggers stream_chat_run)
    with patch("app.services.chat_service.ChatService.get_thread") as mock_get, \
         patch("app.services.chat_service.ChatService.get_latest_pipeline_version"), \
         patch("app.services.chat_service.ChatService.prepare_chat_message") as mock_prep, \
         patch("app.services.chat_service.ChatService.stream_chat_run") as mock_stream:
        mock_get.return_value = fake_thread
        mock_prep.return_value = fake_message
        mock_stream.return_value = {"stream": "mock_response"}
        resp = client.post(
            f"/api/v1/threads/{thread_id}/messages",
            json={"content": "Hello RAG"},
        )
        assert resp.status_code == 200

    # 8. Edit message (PUT & POST /edit)
    with patch("app.services.chat_service.ChatService.get_thread") as mock_get, \
         patch("app.services.chat_service.ChatService.get_latest_pipeline_version"), \
         patch("app.services.chat_service.ChatService.edit_message") as mock_edit, \
         patch("app.services.chat_service.ChatService.stream_chat_run") as mock_stream:
        mock_get.return_value = fake_thread
        mock_edit.return_value = fake_message
        mock_stream.return_value = {"stream": "edited_response"}

        resp1 = client.put(
            f"/api/v1/threads/{thread_id}/messages/{message_id}",
            json={"content": "New prompt"},
        )
        assert resp1.status_code == 200

        resp2 = client.post(
            f"/api/v1/threads/{thread_id}/messages/{message_id}/edit",
            json={"content": "New prompt"},
        )
        assert resp2.status_code == 200

    # 9. Retry message (POST /retry & POST /messages/{id}/retry)
    with patch("app.services.chat_service.ChatService.get_thread") as mock_get, \
         patch("app.services.chat_service.ChatService.get_latest_pipeline_version"), \
         patch("app.services.chat_service.ChatService.resolve_retry_message") as mock_resolve, \
         patch("app.services.chat_service.ChatService.stream_chat_run") as mock_stream:
        mock_get.return_value = fake_thread
        mock_resolve.return_value = fake_message
        mock_stream.return_value = {"stream": "retried_response"}

        resp1 = client.post(f"/api/v1/threads/{thread_id}/retry")
        assert resp1.status_code == 200

        resp2 = client.post(f"/api/v1/threads/{thread_id}/messages/{message_id}/retry")
        assert resp2.status_code == 200

    # 10. Delete thread
    with patch("app.services.chat_service.ChatService.delete_thread") as mock_del:
        mock_del.return_value = None
        resp = client.delete(f"/api/v1/threads/{thread_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True


# =====================================================================
# 7. Pipeline and Pipeline Version Routes
# =====================================================================

def test_e2e_pipeline_and_version_lifecycle(test_client):
    client, _ = test_client
    project_id = uuid4()
    pipeline_id = uuid4()
    version_id = uuid4()

    fake_pipeline = Pipeline(
        id=pipeline_id,
        project_id=project_id,
        user_id=1,
        name="Standard Pipeline",
        description="RAG standard",
    )

    fake_version = PipelineVersion(
        id=version_id,
        pipeline_id=pipeline_id,
        version=1,
        config={"nodes": [{"id": "node1", "type": "retriever"}]},
    )

    # 1. Create pipeline
    with patch("app.services.pipeline_service.PipelineService.create_pipeline") as mock_create:
        mock_create.return_value = fake_pipeline
        resp = client.post(
            f"/api/v1/projects/{project_id}/pipelines",
            json={"name": "Standard Pipeline", "description": "RAG standard"},
        )
        assert resp.status_code == 201
        assert resp.json()["data"]["name"] == "Standard Pipeline"

    # 2. List pipelines
    with patch("app.services.pipeline_service.PipelineService.get_project_pipelines") as mock_list:
        mock_list.return_value = [fake_pipeline]
        resp = client.get(f"/api/v1/projects/{project_id}/pipelines")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 3. Get single pipeline
    with patch("app.services.pipeline_service.PipelineService.get_pipeline") as mock_get:
        mock_get.return_value = fake_pipeline
        resp = client.get(f"/api/v1/pipelines/{pipeline_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(pipeline_id)

    # 4. Update pipeline
    with patch("app.services.pipeline_service.PipelineService.update_pipeline") as mock_up:
        updated = Pipeline(
            id=pipeline_id,
            project_id=project_id,
            user_id=1,
            name="Updated Pipeline",
            description="RAG standard",
        )
        mock_up.return_value = updated
        resp = client.patch(
            f"/api/v1/pipelines/{pipeline_id}",
            json={"name": "Updated Pipeline"},
        )
        assert resp.status_code == 200
        assert resp.json()["data"]["name"] == "Updated Pipeline"

    # 5. Create pipeline version
    with patch("app.services.pipeline_service.PipelineService.create_pipeline_version") as mock_create_v:
        mock_create_v.return_value = fake_version
        resp = client.post(
            f"/api/v1/pipelines/{pipeline_id}/versions",
            json={
                "version": 1,
                "config": {"nodes": [{"id": "node1", "type": "retriever"}]},
            },
        )
        assert resp.status_code == 201
        assert resp.json()["data"]["version"] == 1

    # 6. List pipeline versions
    with patch("app.services.pipeline_service.PipelineService.get_pipeline_versions") as mock_list_v:
        mock_list_v.return_value = [fake_version]
        resp = client.get(f"/api/v1/pipelines/{pipeline_id}/versions")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 7. Get single pipeline version
    with patch("app.services.pipeline_service.PipelineService.get_pipeline_version") as mock_get_v:
        mock_get_v.return_value = fake_version
        resp = client.get(f"/api/v1/pipeline-versions/{version_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(version_id)

    # 8. Update pipeline version
    with patch("app.services.pipeline_service.PipelineService.update_pipeline_version") as mock_up_v:
        mock_up_v.return_value = fake_version
        resp = client.patch(
            f"/api/v1/pipeline-versions/{version_id}",
            json={"config": {"nodes": []}},
        )
        assert resp.status_code == 200

    # 9. Prune versions
    with patch("app.services.pipeline_service.PipelineService.prune_pipeline_versions") as mock_prune:
        mock_prune.return_value = {"deleted_count": 2, "deleted_version_ids": [uuid4(), uuid4()]}
        resp = client.post(f"/api/v1/pipelines/{pipeline_id}/prune-versions")
        assert resp.status_code == 200
        assert resp.json()["data"]["deleted_count"] == 2

    # 10. Delete pipeline version
    with patch("app.services.pipeline_service.PipelineService.delete_pipeline_version") as mock_del_v:
        mock_del_v.return_value = None
        resp = client.delete(f"/api/v1/pipeline-versions/{version_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True

    # 11. Delete pipeline
    with patch("app.services.pipeline_service.PipelineService.delete_pipeline") as mock_del:
        mock_del.return_value = None
        resp = client.delete(f"/api/v1/pipelines/{pipeline_id}")
        assert resp.status_code == 200
        assert resp.json()["success"] is True


# =====================================================================
# 8. Run Routes
# =====================================================================

def test_e2e_runs_lifecycle(test_client):
    client, _ = test_client
    run_id = uuid4()
    msg_id = uuid4()

    fake_run = Run(
        id=run_id,
        thread_id=uuid4(),
        run_type="chat",
        status="completed",
        steps=[],
    )

    fake_step = RunStep(
        id=uuid4(),
        run_id=run_id,
        step_type="retrieval",
        sequence=1,
        status="completed",
    )
    fake_step.metadata_ = {}

    # 1. Get run details
    with patch("app.services.run_service.RunService.get_run_with_steps") as mock_run:
        mock_run.return_value = fake_run
        resp = client.get(f"/api/v1/runs/{run_id}")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(run_id)

    # 2. Get run steps
    with patch("app.services.run_service.RunService.get_run_steps") as mock_steps:
        mock_steps.return_value = [fake_step]
        resp = client.get(f"/api/v1/runs/{run_id}/steps")
        assert resp.status_code == 200
        assert len(resp.json()["data"]) == 1

    # 3. Get message run steps
    with patch("app.services.run_service.RunService.get_message_run_steps") as mock_msg_run:
        mock_msg_run.return_value = fake_run
        resp = client.get(f"/api/v1/messages/{msg_id}/run-steps")
        assert resp.status_code == 200
        assert resp.json()["data"]["id"] == str(run_id)

    # 4. Cancel run
    with patch("app.services.run_service.RunService.cancel_run") as mock_cancel:
        in_prog_run = Run(
            id=run_id,
            thread_id=uuid4(),
            run_type="chat",
            status="cancelled",
            steps=[],
        )
        mock_cancel.return_value = in_prog_run
        resp = client.post(f"/api/v1/runs/{run_id}/cancel")
        assert resp.status_code == 200
        assert resp.json()["data"]["status"] == "cancelled"


# =====================================================================
# 9. SSE Routes
# =====================================================================

def test_e2e_sse_endpoints(test_client):
    client, _ = test_client

    # 1. OPTIONS /api/v1/sse/stream
    resp = client.options("/api/v1/sse/stream")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}

    # 2. POST /api/v1/sse/notify
    with patch("app.core.sse.publisher.publish", new_callable=AsyncMock) as mock_pub:
        mock_pub.return_value = None
        resp = client.post("/api/v1/sse/notify?message=HelloTest")
        assert resp.status_code == 200
        assert resp.json() == {"status": "event published"}
