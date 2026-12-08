"""drop_tool_calls_table

Revision ID: fec550b40eb4
Revises: 74415a46bb0c
Create Date: 2026-12-04 17:59:23.277566

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'fec550b40eb4'
down_revision: Union[str, Sequence[str], None] = '74415a46bb0c'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: drop tool_calls table."""
    op.drop_index(op.f('ix_tool_calls_call_id'), table_name='tool_calls')
    op.drop_table('tool_calls')


def downgrade() -> None:
    """Downgrade schema: recreate tool_calls table."""
    op.create_table(
        'tool_calls',
        sa.Column('run_id', sa.UUID(), nullable=False),
        sa.Column('message_id', sa.UUID(), nullable=True),
        sa.Column('tool_name', sa.String(length=255), nullable=False),
        sa.Column('call_id', sa.String(length=255), nullable=True),
        sa.Column('arguments', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('result', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('status', sa.String(length=30), nullable=False),
        sa.Column('error', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('id', sa.UUID(), nullable=False),
        sa.ForeignKeyConstraint(['message_id'], ['messages.id'], ondelete='SET NULL'),
        sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_tool_calls_call_id'), 'tool_calls', ['call_id'], unique=False)

