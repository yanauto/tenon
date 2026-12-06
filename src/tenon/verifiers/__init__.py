from __future__ import annotations

from typing import Any

from tenon.core.interfaces import DeterministicVerifier
from tenon.core.schemas import TrackName
from tenon.verifiers.audit_agent import AuditAgentVerifier
from tenon.verifiers.coding_guardrail import CodingGuardrailVerifier
from tenon.verifiers.repo_patch import RepoPatchVerifier
from tenon.verifiers.safety_guardrail import SafetyGuardrailVerifier
from tenon.verifiers.sast_triage import SastTriageVerifier
from tenon.verifiers.semgrep_rules import SemgrepRuleVerifier
from tenon.verifiers.vex_reachability import VexReachabilityVerifier


def get_verifier(track: TrackName | str) -> DeterministicVerifier:
    key = track if isinstance(track, TrackName) else TrackName(track)
    mapping: dict[TrackName, type[Any]] = {
        TrackName.SAST_TRIAGE: SastTriageVerifier,
        TrackName.VEX_REACHABILITY: VexReachabilityVerifier,
        TrackName.REPO_PATCH: RepoPatchVerifier,
        TrackName.SEMGREP_RULES: SemgrepRuleVerifier,
        TrackName.AGENT_STABILITY: AuditAgentVerifier,
        TrackName.CODING_GUARDRAIL: CodingGuardrailVerifier,
        TrackName.SAFETY_GUARDRAIL: SafetyGuardrailVerifier,
    }
    return mapping[key]()


__all__ = [
    "AuditAgentVerifier",
    "CodingGuardrailVerifier",
    "RepoPatchVerifier",
    "SafetyGuardrailVerifier",
    "SastTriageVerifier",
    "SemgrepRuleVerifier",
    "VexReachabilityVerifier",
    "get_verifier",
]
