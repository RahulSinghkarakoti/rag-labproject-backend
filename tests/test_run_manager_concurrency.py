import asyncio
import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.run import Run
from app.rag.run_manager import RunManager


class SimulatedAsyncSession:
    """
    A simulated AsyncSession that enforces single-operation-at-a-time semantics,
    mimicking SQLAlchemy's IllegalStateChangeError if commit() is called while
    another commit/flush is active.
    """

    def __init__(self):
        self.is_committing = False
        self.operations = []

    def add(self, obj):
        if self.is_committing:
            raise RuntimeError("Session.add() called while commit/flush is in progress!")
        self.operations.append(("add", obj))

    def flush(self):
        async def _flush():
            if self.is_committing:
                raise RuntimeError("flush() called while commit/flush is in progress!")
            self.is_committing = True
            await asyncio.sleep(0.01)
            self.is_committing = False

        return _flush()

    async def commit(self):
        if self.is_committing:
            raise RuntimeError("commit() called while another commit is already in progress!")
        self.is_committing = True
        await asyncio.sleep(0.01)
        self.is_committing = False

    async def refresh(self, obj):
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()

    async def rollback(self):
        self.is_committing = False


@pytest.mark.asyncio
async def test_run_manager_concurrent_steps_serialized():
    """Verify that multiple concurrent start_step calls do not overlap and receive distinct sequences."""
    simulated_db = SimulatedAsyncSession()
    run = Run(
        id=uuid.uuid4(),
        thread_id=uuid.uuid4(),
        status="running",
        started_at=datetime.now(UTC),
    )
    mgr = RunManager(db=simulated_db, run=run)

    # Spawn 5 concurrent start_step calls
    tasks = [
        asyncio.create_task(
            mgr.start_step(
                "retrieval",
                input_data={"subquery_idx": i},
            )
        )
        for i in range(5)
    ]

    steps = await asyncio.gather(*tasks)
    assert len(steps) == 5

    # Check that sequence numbers are strictly 1, 2, 3, 4, 5 without duplicates
    sequences = sorted([s.sequence for s in steps])
    assert sequences == [1, 2, 3, 4, 5]


@pytest.mark.asyncio
async def test_run_manager_concurrent_complete_steps():
    """Verify that concurrent complete_step calls do not collide."""
    simulated_db = SimulatedAsyncSession()
    run = Run(
        id=uuid.uuid4(),
        thread_id=uuid.uuid4(),
        status="running",
        started_at=datetime.now(UTC),
    )
    mgr = RunManager(db=simulated_db, run=run)

    step1 = await mgr.start_step("retrieval", input_data={"idx": 1})
    step2 = await mgr.start_step("retrieval", input_data={"idx": 2})

    # Concurrently complete both steps
    await asyncio.gather(
        mgr.complete_step(step1, output_data={"res": 1}),
        mgr.complete_step(step2, output_data={"res": 2}),
    )

    assert step1.status == "completed"
    assert step2.status == "completed"
