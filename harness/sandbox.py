"""Isolated sandbox execution for checkpoint mutations."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

from harness.edit_schema import WeightDiff, WeightEdit
from harness.model_handle import ModelHandle


@dataclass
class SandboxResult:
    """Result of executing a proposed edit inside an isolated sandbox."""

    success: bool
    before_hash: str
    after_hash: str
    diff: WeightDiff | None
    error: str | None = None
    candidate_handle: ModelHandle | None = None


class SandboxRunner:
    """
    Executes checkpoint mutations against an isolated ephemeral clone
    so that failed or unsafe edits never contaminate the live handle.
    """

    def execute_edit(self, base_handle: ModelHandle, edit: WeightEdit) -> SandboxResult:
        before_hash = base_handle.checkpoint_hash()
        ephemeral = base_handle.clone()
        try:
            after_hash = ephemeral.apply_edit(edit)
            diff = base_handle.diff(ephemeral)
            return SandboxResult(
                success=True,
                before_hash=before_hash,
                after_hash=after_hash,
                diff=diff,
                candidate_handle=ephemeral,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxResult(
                success=False,
                before_hash=before_hash,
                after_hash=before_hash,
                diff=None,
                error=str(exc),
                candidate_handle=None,
            )

    def run_isolated_fn(self, base_handle: ModelHandle, fn: Callable[[ModelHandle], None]) -> SandboxResult:
        before_hash = base_handle.checkpoint_hash()
        ephemeral = base_handle.clone()
        try:
            fn(ephemeral)
            after_hash = ephemeral.checkpoint_hash()
            diff = base_handle.diff(ephemeral)
            return SandboxResult(
                success=True,
                before_hash=before_hash,
                after_hash=after_hash,
                diff=diff,
                candidate_handle=ephemeral,
            )
        except Exception as exc:  # noqa: BLE001
            return SandboxResult(
                success=False,
                before_hash=before_hash,
                after_hash=before_hash,
                diff=None,
                error=str(exc),
                candidate_handle=None,
            )
