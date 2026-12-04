from uuid import UUID

from fastapi import APIRouter, Depends, File, Query, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user
from app.database.database import get_db
from app.models.user import User
from app.schemas.common import APIResponse
from app.schemas.document import (
    DocumentChunkResponse,
    DocumentResponse,
    PaginatedDocumentChunksResponse,
    UploadDocumentsResponse,
)
from app.schemas.knowledge_base import KnowledgeBaseStatsResponse
from app.services.document_service import DocumentService

router = APIRouter(
    tags=["Documents"],
)


@router.get(
    "/projects/{project_id}/knowledge-bases/{kb_id}/documents",
    response_model=APIResponse[list[DocumentResponse]],
)
async def get_knowledge_base_documents(
    project_id: UUID,
    kb_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    documents = await service.get_documents(
        project_id=project_id,
        kb_id=kb_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message="Documents retrieved successfully",
        data=[DocumentResponse.model_validate(d) for d in documents],
    )


@router.get(
    "/projects/{project_id}/knowledge-bases/{kb_id}/documents/{document_id}",
    response_model=APIResponse[DocumentResponse],
)
async def get_document(
    project_id: UUID,
    kb_id: UUID,
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    document = await service.get_document(
        project_id=project_id,
        kb_id=kb_id,
        document_id=document_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message="Document retrieved successfully",
        data=DocumentResponse.model_validate(document),
    )


@router.post(
    "/projects/{project_id}/knowledge-bases/{kb_id}/upload-files",
    response_model=APIResponse[UploadDocumentsResponse],
)
async def upload_multiple_files(
    project_id: UUID,
    kb_id: UUID,
    files: list[UploadFile] = File(...),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    processed_documents = await service.process_uploads(
        project_id=project_id,
        kb_id=kb_id,
        files=files,
        current_user=current_user,
    )
    doc_dtos = [DocumentResponse.model_validate(doc) for doc in processed_documents]
    return APIResponse(
        success=True,
        message=f"{len(doc_dtos)} file(s) processed successfully",
        data=UploadDocumentsResponse(
            project_id=project_id,
            knowledge_base_id=kb_id,
            documents=doc_dtos,
            total=len(files),
        ),
    )


@router.delete(
    "/projects/{project_id}/knowledge-bases/{kb_id}/documents/{document_id}",
    response_model=APIResponse[None],
)
async def delete_document(
    project_id: UUID,
    kb_id: UUID,
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    await service.delete_document(
        project_id=project_id,
        kb_id=kb_id,
        document_id=document_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message="Document deleted successfully",
        data=None,
    )


@router.get(
    "/projects/{project_id}/knowledge-bases/{kb_id}/documents/{document_id}/chunks",
    response_model=APIResponse[PaginatedDocumentChunksResponse],
)
async def get_document_chunks(
    project_id: UUID,
    kb_id: UUID,
    document_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    search: str | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    chunks, total = await service.get_document_chunks(
        project_id=project_id,
        kb_id=kb_id,
        document_id=document_id,
        user_id=current_user.id,
        limit=limit,
        offset=offset,
        search=search,
    )
    return APIResponse(
        success=True,
        message="Document chunks retrieved successfully",
        data=PaginatedDocumentChunksResponse(
            items=[DocumentChunkResponse.model_validate(c) for c in chunks],
            total=total,
            offset=offset,
            limit=limit,
            has_more=(offset + len(chunks)) < total,
        ),
    )


@router.post(
    "/projects/{project_id}/knowledge-bases/{kb_id}/documents/{document_id}/reprocess",
    response_model=APIResponse[DocumentResponse],
)
async def reprocess_document(
    project_id: UUID,
    kb_id: UUID,
    document_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    doc = await service.reprocess_document(
        project_id=project_id,
        kb_id=kb_id,
        document_id=document_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message="Document re-queued for processing",
        data=DocumentResponse.model_validate(doc),
    )


@router.post(
    "/projects/{project_id}/knowledge-bases/{kb_id}/reindex",
    response_model=APIResponse[dict],
)
async def reindex_knowledge_base(
    project_id: UUID,
    kb_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    result = await service.reindex_knowledge_base(
        project_id=project_id,
        kb_id=kb_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message=f"Reindexed {result['queued_count']} of {result['total_documents']} document(s)",
        data=result,
    )


@router.get(
    "/projects/{project_id}/knowledge-bases/{kb_id}/stats",
    response_model=APIResponse[KnowledgeBaseStatsResponse],
)
async def get_knowledge_base_stats(
    project_id: UUID,
    kb_id: UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    service = DocumentService(db)
    stats = await service.get_kb_stats(
        project_id=project_id,
        kb_id=kb_id,
        user_id=current_user.id,
    )
    return APIResponse(
        success=True,
        message="Knowledge base statistics retrieved successfully",
        data=KnowledgeBaseStatsResponse.model_validate(stats),
    )
