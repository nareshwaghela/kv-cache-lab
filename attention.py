"""Compare dense and segmented single-step grouped-query attention on synthetic KV."""
import numpy as np
from lab import HEADS, WIDTH

rng = np.random.default_rng(42)


def block(n):
    return rng.standard_normal((2, HEADS, n, WIDTH), dtype=np.float32).astype(np.float16)


def attend(q, parts):
    # One global softmax, even when the keys reside in separate blocks.
    scores = [q @ k.astype(np.float32).swapaxes(-2, -1) / np.sqrt(np.float32(WIDTH))
              for k, _ in parts]
    peak = np.maximum.reduce([x.max(-1, keepdims=True) for x in scores])
    weights = [np.exp(x - peak) for x in scores]
    denom = sum(w.sum(-1, keepdims=True) for w in weights)
    return sum(w @ v.astype(np.float32) for w, (_, v) in zip(weights, parts)) / denom


if __name__ == '__main__':
    prefix = block(6144)
    for i in range(2):
        tail = block(2048)
        q = rng.standard_normal((HEADS, 7, WIDTH), dtype=np.float32)
        dense = attend(q, [np.concatenate([prefix, tail], axis=2)])
        split = attend(q, [prefix, tail])
        np.testing.assert_allclose(dense, split, atol=1e-6, rtol=0)
        print(f"session {i+1} max absolute difference {np.max(abs(dense-split)):.9g}")
