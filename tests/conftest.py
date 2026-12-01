"""Shared test fixtures and database mocks."""

from typing import Any


class MockResult:
    """Mock SQLAlchemy Result for async queries."""

    def __init__(
        self,
        one: Any = None,
        all_vals: list[Any] | None = None,
        scalar_val: Any = None,
        value: Any = None,
        values: list[Any] | None = None,
    ):
        self._one = one if one is not None else value
        self._all_vals = all_vals if all_vals is not None else (values or [])
        self._scalar = scalar_val if scalar_val is not None else value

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


class MockDB:
    """Mock SQLAlchemy AsyncSession for unit testing services."""

    def __init__(self, scalar_return: Any = None, execute_return: Any = None):
        self.scalar_return = scalar_return
        self.execute_return = execute_return
        self.added: list[Any] = []
        self.deleted: list[Any] = []
        self.committed = False
        self.flushed = False

    async def scalar(self, stmt):
        if callable(self.scalar_return):
            return self.scalar_return(stmt)
        return self.scalar_return

    async def scalars(self, stmt):
        if callable(self.scalar_return):
            vals = self.scalar_return(stmt)
            return MockResult(all_vals=vals if isinstance(vals, list) else [])
        return MockResult(all_vals=self.scalar_return if isinstance(self.scalar_return, list) else [])

    async def execute(self, stmt):
        if callable(self.execute_return):
            return self.execute_return(stmt)
        if isinstance(self.execute_return, MockResult):
            return self.execute_return
        if self.execute_return is not None:
            return MockResult(one=self.execute_return)
        if self.scalar_return is not None:
            return MockResult(one=self.scalar_return, value=self.scalar_return)
        return MockResult()

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        self.flushed = True

    async def commit(self):
        self.committed = True

    async def refresh(self, obj):
        pass

    async def delete(self, obj):
        self.deleted.append(obj)
