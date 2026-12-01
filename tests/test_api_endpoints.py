from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.api.auth import oauth_login
from app.api.documents import get_document
from app.api.knowledge_base import get_knowledge_base_documents, update_knowledge_base
from app.api.projects import get_project
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.models.project import Project
from app.schemas.auth import OAuthLoginRequest
from app.schemas.knowledge_base import KnowledgeBaseUpdateRequest


class FakeResult:
    def __init__(self, one=None, all_vals=None):
        self._one = one
        self._all_vals = all_vals or []

    def scalar_one_or_none(self):
        return self._one

    def scalar_one(self):
        return self._one

    def scalars(self):
        return self

    def all(self):
        return self._all_vals


class FakeDB:
    def __init__(self, execute_return=None):
        self.execute_return = execute_return

    async def execute(self, stmt):
        if callable(self.execute_return):
            return self.execute_return(stmt)
        return FakeResult(one=self.execute_return)


@pytest.mark.anyio
async def test_get_project_success():
    project_id = uuid4()
    user = SimpleNamespace(id=1)
    fake_project = Project(id=project_id, user_id=1, name="My Project", description="Test")

    db = FakeDB(execute_return=fake_project)
    response = await get_project(project_id=project_id, current_user=user, db=db)

    assert response.success is True
    assert response.data.id == project_id
    assert response.data.name == "My Project"


@pytest.mark.anyio
async def test_get_project_not_found():
    project_id = uuid4()
    user = SimpleNamespace(id=1)

    db = FakeDB(execute_return=None)
    with pytest.raises(HTTPException) as exc_info:
        await get_project(project_id=project_id, current_user=user, db=db)

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Project not found"


@pytest.mark.anyio
async def test_get_document_success():
    project_id = uuid4()
    kb_id = uuid4()
    doc_id = uuid4()
    user = SimpleNamespace(id=1)

    fake_kb = KnowledgeBase(id=kb_id, project_id=project_id, user_id=1)
    fake_doc = Document(
        id=doc_id,
        knowledge_base_id=kb_id,
        name="doc.pdf",
        status="completed",
        size_bytes=1024,
    )

    def execute_handler(stmt):
        stmt_str = str(stmt)
        if "knowledge_bases" in stmt_str:
            return FakeResult(one=fake_kb)
        return FakeResult(one=fake_doc)

    db = FakeDB(execute_return=execute_handler)
    response = await get_document(
        project_id=project_id,
        kb_id=kb_id,
        document_id=doc_id,
        current_user=user,
        db=db,
    )

    assert response.success is True
    assert response.data.id == doc_id
    assert response.data.name == "doc.pdf"


@pytest.mark.anyio
async def test_get_document_not_found():
    project_id = uuid4()
    kb_id = uuid4()
    doc_id = uuid4()
    user = SimpleNamespace(id=1)

    fake_kb = KnowledgeBase(id=kb_id, project_id=project_id, user_id=1)

    def execute_handler(stmt):
        stmt_str = str(stmt)
        if "knowledge_bases" in stmt_str:
            return FakeResult(one=fake_kb)
        return FakeResult(one=None)

    db = FakeDB(execute_return=execute_handler)
    with pytest.raises(HTTPException) as exc_info:
        await get_document(
            project_id=project_id,
            kb_id=kb_id,
            document_id=doc_id,
            current_user=user,
            db=db,
        )

    assert exc_info.value.status_code == 404
    assert exc_info.value.detail == "Document not found"


def test_v1_mount_routes():
    from fastapi import FastAPI

    from app.api.router import register_routers

    app = FastAPI()
    register_routers(app)
    openapi = app.openapi()
    paths = set(openapi["paths"].keys())

    api_paths = {p for p in paths if p.startswith("/api/") and not p.startswith("/api/v1/")}
    v1_paths = {p for p in paths if p.startswith("/api/v1/")}

    assert len(v1_paths) > 0, "No /api/v1 routes found"
    assert len(api_paths) == 0, f"Found unversioned /api routes that should be disabled: {api_paths}"


@pytest.mark.anyio
async def test_get_knowledge_base_documents_rejects_unowned_kb():
    project_id = uuid4()
    foreign_kb_id = uuid4()
    user = SimpleNamespace(id=1)

    class FakeDBLocal:
        async def execute(self, stmt):
            return FakeResult(Project(id=project_id, user_id=1, name="Proj"))

        async def scalar(self, stmt):
            return None

    with pytest.raises(HTTPException) as exc_info:
        await get_knowledge_base_documents(
            project_id=project_id,
            kb_id=foreign_kb_id,
            current_user=user,
            db=FakeDBLocal(),
        )
    assert exc_info.value.status_code == 404


@pytest.mark.anyio
async def test_update_knowledge_base_succeeds_and_returns_doc_count():
    project_id = uuid4()
    kb_id = uuid4()
    user = SimpleNamespace(id=1)
    kb = KnowledgeBase(
        id=kb_id,
        project_id=project_id,
        user_id=1,
        name="Old Name",
        description="Old",
        chunking_config={"strategy": "recursive", "chunk_size": 1000, "chunk_overlap": 200},
        embedding_config={"model": "all-MiniLM-L6-v2"},
        indexing_config={},
        metadata_={},
    )

    class FakeDBLocal:
        def __init__(self):
            self.calls = 0

        async def execute(self, stmt):
            self.calls += 1
            if self.calls == 1:
                return FakeResult(one=Project(id=project_id, user_id=1, name="Proj"))
            if self.calls == 2:
                return FakeResult(one=kb)
            return FakeResult(one=3)

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    resp = await update_knowledge_base(
        project_id=project_id,
        kb_id=kb_id,
        payload=KnowledgeBaseUpdateRequest(name="New Name"),
        current_user=user,
        db=FakeDBLocal(),
    )
    assert resp.success is True
    assert resp.data.name == "New Name"
    assert resp.data.document_count == 3


@pytest.mark.anyio
async def test_oauth_login_rejects_bad_internal_secret():
    request = SimpleNamespace(headers={"X-Internal-Auth": "wrong-secret"})
    payload = OAuthLoginRequest(
        provider="google",
        provider_user_id="123",
        email="user@example.com",
        name="User",
    )
    with pytest.raises(HTTPException) as exc_info:
        await oauth_login(request=request, data=payload, db=SimpleNamespace())
    assert exc_info.value.status_code == 401




