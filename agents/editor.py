"""Editor agent: applies approved EditProposal inside the SandboxRunner."""

from __future__ import annotations

from dataclasses import dataclass

from agents.hypernetwork import HypernetworkCompiler
from harness.edit_schema import EditProposal, WeightDiff
from harness.model_handle import ModelHandle
from harness.sandbox import SandboxResult, SandboxRunner


@dataclass
class EditorOutput:
    success: bool
    before_hash: str
    after_hash: str
    candidate_handle: ModelHandle | None
    diff: WeightDiff | None
    kl_divergence: float = 0.0
    error: str | None = None


class Editor:
    """Executes Direct WSP or Hypernetwork proposals strictly inside a SandboxRunner."""

    def __init__(
        self,
        sandbox: SandboxRunner | None = None,
        hypernetwork: HypernetworkCompiler | None = None,
    ) -> None:
        self.sandbox = sandbox or SandboxRunner()
        self.hypernetwork = hypernetwork or HypernetworkCompiler()

    def apply(self, base_handle: ModelHandle, proposal: EditProposal) -> EditorOutput:
        if proposal.mode == "direct_wsp":
            assert proposal.direct_edit is not None
            res: SandboxResult = self.sandbox.execute_edit(base_handle, proposal.direct_edit)
            return EditorOutput(
                success=res.success,
                before_hash=res.before_hash,
                after_hash=res.after_hash,
                candidate_handle=res.candidate_handle,
                diff=res.diff,
                kl_divergence=0.0,
                error=res.error,
            )

        assert proposal.hyper_edit is not None
        hyper_spec = proposal.hyper_edit
        kl_holder: dict[str, float] = {"kl": 0.0}

        def _compile_fn(ephemeral: ModelHandle) -> None:
            kl_holder["kl"] = self.hypernetwork.compile_and_apply(ephemeral, hyper_spec)

        res = self.sandbox.run_isolated_fn(base_handle, _compile_fn)
        return EditorOutput(
            success=res.success,
            before_hash=res.before_hash,
            after_hash=res.after_hash,
            candidate_handle=res.candidate_handle,
            diff=res.diff,
            kl_divergence=kl_holder["kl"],
            error=res.error,
        )
