"""Order-independent scalar random draws for AMBER activations."""

from hashlib import blake2b
from typing import Any, Iterable

import numpy as np


DRAW_ALGORITHM = "blake2b-53-v1"
_INV_2_53 = 1.0 / (1 << 53)


def keyed_uniform(seed: int, step: int, agent_id: int, event: str, index: int) -> float:
    """Map a draw key to an exactly representable uniform value in [0, 1)."""
    key = f"{seed}:{step}:{agent_id}:{index}:".encode("ascii") + event.encode("utf-8")
    digest = blake2b(key, digest_size=8, person=b"ambr-draw-v1").digest()
    return (int.from_bytes(digest, "big") >> 11) * _INV_2_53


def keyed_uniform_array(
    seed: int,
    step: int,
    agent_ids: Iterable[Any],
    event: str,
    index: int = 0,
) -> np.ndarray:
    """Vectorized batch equivalent of :func:`keyed_uniform`, bit-for-bit identical."""
    ids = list(agent_ids)
    if not ids:
        return np.empty(0, dtype=np.float64)
    prefix = f"{seed}:{step}:".encode("ascii")
    suffix = f":{index}:".encode("ascii") + event.encode("utf-8")
    out = np.empty(len(ids), dtype=np.float64)
    for pos, aid in enumerate(ids):
        digest = blake2b(
            prefix + str(aid).encode("ascii") + suffix,
            digest_size=8,
            person=b"ambr-draw-v1",
        ).digest()
        out[pos] = (int.from_bytes(digest, "big") >> 11) * _INV_2_53
    return out
