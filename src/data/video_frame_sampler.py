import numpy as np


def sample_indices(num_frames: int, T: int, mode: str = "uniform", rng: np.random.RandomState | None = None):
    if num_frames <= 0:
        return np.zeros(T, dtype=int)
    if mode == "uniform":
        return np.linspace(0, max(num_frames - 1, 0), T).astype(int)
    if mode == "consecutive":
        if num_frames >= T:
            start = 0 if rng is None else rng.randint(0, num_frames - T + 1)
            return np.arange(start, start + T, dtype=int)
        idxs = np.arange(0, num_frames, dtype=int)
        pad = np.full(T - num_frames, idxs[-1] if len(idxs) > 0 else 0, dtype=int)
        return np.concatenate([idxs, pad])
    if mode == "random_uniform":
        rng = rng or np.random.RandomState(42)
        return np.sort(rng.randint(0, max(num_frames, 1), size=T)).astype(int)
    return np.linspace(0, max(num_frames - 1, 0), T).astype(int)





