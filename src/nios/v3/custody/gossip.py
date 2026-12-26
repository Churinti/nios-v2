"""Deterministic gossip simulation and D6 custody divergence handling."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from nios.v3.custody.errors import CustodyDivergenceError
from nios.v3.custody.ledger import CustodyLedger
from nios.v3.custody.merkle import merkle_root
from nios.v3.hyperscanning.fsm import SubjectFSM
from nios.v3.transport.errors import InvalidSessionError


class GossipNode:
    """Simulated custody node with FSM, ledger segment and archived segments."""

    def __init__(
        self,
        node_id: str,
        session_nonce: int,
        *,
        subject_ids: Sequence[str],
        ledger: CustodyLedger | None = None,
    ) -> None:
        if session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        self.node_id = node_id
        self.session_nonce = session_nonce
        self.fsm = SubjectFSM(list(subject_ids))
        self.ledger = ledger if ledger is not None else CustodyLedger(node_id, session_nonce)
        self.archived_segments: list[dict[str, Any]] = []
        self.diverged = False

    def isolate(self, reason: str) -> None:
        """Enter terminal M for the divergent peer and mark the node isolated."""
        self.diverged = True
        self.fsm.mark_mission_abort(self.node_id, reason)

    def reset_stream(self, new_session_nonce: int) -> None:
        """Archive the old segment and start a new session ledger segment."""
        if new_session_nonce == 0:
            raise InvalidSessionError("zero session nonce")
        self.archived_segments.append(
            {
                "session_nonce": self.ledger.session_nonce,
                "entries": self.ledger.entries,
                "root": self.ledger.root,
            }
        )
        self.ledger = CustodyLedger(self.node_id, new_session_nonce)
        self.session_nonce = new_session_nonce
        self.diverged = False
        self.fsm.reset_stream(self.node_id)


def reconcile(observer: GossipNode, peer: GossipNode) -> bool:
    """Compare roots; equal roots sync, same-length divergence isolates observer."""
    observer_length = len(observer.ledger.entries)
    peer_length = len(peer.ledger.entries)
    if observer_length == peer_length:
        if observer.ledger.root == peer.ledger.root:
            return True
        observer.isolate("custody_divergence")
        raise CustodyDivergenceError(
            "merkle root divergence at the same sequence length"
        )
    if observer_length > peer_length:
        prefix = observer.ledger.entries[:peer_length]
        if merkle_root(prefix) == peer.ledger.root:
            return True
    elif peer_length > observer_length:
        prefix = peer.ledger.entries[:observer_length]
        if merkle_root(prefix) == observer.ledger.root:
            return True
    observer.isolate("custody_divergence")
    raise CustodyDivergenceError("merkle root divergence between peers")


class GossipNetwork:
    """Deterministic in-memory gossip network with seeded drops and retries."""

    def __init__(
        self,
        nodes: Sequence[GossipNode],
        *,
        seed: int = 42,
        drop_rate: float = 0.0,
        max_attempts: int = 64,
    ) -> None:
        if not nodes:
            raise ValueError("gossip network requires at least one node")
        if not 0.0 <= drop_rate <= 1.0:
            raise ValueError("drop_rate must be in 0..1")
        self._nodes = list(nodes)
        self._seed = seed
        self._drop_rate = drop_rate
        self._max_attempts = max_attempts

    def sync(self) -> dict[str, Any]:
        """Exchange roots until all nodes converge; drops retry deterministically."""
        rng = np.random.default_rng(self._seed)
        drops = 0
        divergences: list[str] = []
        converged = False
        for attempt in range(self._max_attempts):
            delivered = 0
            for observer in self._nodes:
                for peer in self._nodes:
                    if observer is peer:
                        continue
                    if rng.random() < self._drop_rate:
                        drops += 1
                        continue
                    delivered += 1
                    try:
                        reconcile(observer, peer)
                    except CustodyDivergenceError:
                        divergences.append(observer.node_id)
                        raise
            roots = {node.ledger.root for node in self._nodes}
            # Keep three confirmation rounds so seeded drops are exercised.
            if len(roots) == 1 and delivered > 0 and attempt >= 2:
                converged = True
                break
        return {
            "converged": converged,
            "divergences": divergences,
            "roots": {node.node_id: node.ledger.root for node in self._nodes},
            "drops": drops,
        }


__all__ = ["GossipNetwork", "GossipNode", "reconcile"]
