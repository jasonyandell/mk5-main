"""Concrete book strategies for BookStrategyPlayer.

The first encoded tactic is `singleton_lead_to_void` — lead a lone off-suit to
create a void, then ruff that suit when it returns. It is the multi-step plan
Lens v1 could not measure and the re-test of the contradicted Wave-2.C result
(`[[w42-bookval-v1-wave2-void-creation]]`) at a multi-step abstraction.
"""
from .singleton_lead_to_void import SingletonLeadToVoid

__all__ = ["SingletonLeadToVoid"]
