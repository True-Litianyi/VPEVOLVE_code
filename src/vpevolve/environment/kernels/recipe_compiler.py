"""Compose global edits with retained Poly/Metal displacement rules."""

from .spatial_rules import (
    render as render,
    strip as strip,
    protected_projection as protected_projection,
    semantic_recipe_key as semantic_recipe_key,
    validate_transition as validate_transition,
)
from .spatial_rules import unpack as unpack
from .recipe_validation import NUMERIC as NUMERIC
from .common import require
from . import spatial_rules as spatial
from . import local_feedback as feedback
import hashlib, copy


def compile_proposal(
    proposal,
    *,
    parent_deck,
    parent,
    task,
    policy,
    manual,
    hotspot_ids=None,
    evaluated_recipe_keys=(),
):
    kwargs = dict(
        parent=parent,
        task=task,
        policy=policy,
        manual=manual,
        hotspot_ids=hotspot_ids,
        evaluated_recipe_keys=evaluated_recipe_keys,
    )
    if proposal.get("capability") == "shared-local-displacement/v1":
        return spatial.compile_proposal(proposal, parent_deck=parent_deck, **kwargs)
    try:
        require(
            parent["deck_sha256"] == hashlib.sha256(parent_deck.encode()).hexdigest(),
            "parent_recipe_changed",
        )
        require(
            proposal["parent_deck_sha256"] == parent["deck_sha256"]
            and proposal["parent_record_sha256"] == parent["record_sha256"],
            "proposal_parent_changed",
        )
        clean, actions = spatial.strip(parent_deck)
        if not actions:
            return feedback.compile_proposal(
                proposal, parent_deck=parent_deck, **kwargs
            )
        translated = copy.deepcopy(proposal)
        translated_parent = dict(
            parent, deck_sha256=hashlib.sha256(clean.encode()).hexdigest()
        )
        translated["parent_deck_sha256"] = translated_parent["deck_sha256"]
        result = feedback.compile_proposal(
            translated,
            parent_deck=clean,
            **{**kwargs, "parent": translated_parent, "evaluated_recipe_keys": []},
        )
        require(
            result.get("execute"),
            "underlying_global_rejected:" + str(result.get("reason")),
        )
        child = spatial.render(result["child_deck"], actions)
        require(
            spatial.protected_projection(child)
            == spatial.protected_projection(parent_deck),
            "protected_contract_changed",
        )
        key = spatial.semantic_recipe_key(child)
        require(
            key != spatial.semantic_recipe_key(parent_deck)
            and key not in evaluated_recipe_keys,
            "duplicate_composite_recipe",
        )
        return {
            **result,
            "child_deck": child,
            "physical_recipe_key": key,
            "audit": {
                "schema": "global-with-retained-displacement/v1",
                "parent": parent,
                "retained_actions": actions,
                "underlying_audit": result["audit"],
            },
        }
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"execute": False, "reason": str(exc)}
