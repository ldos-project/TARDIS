"""
TARDIS temporal relationship sketch (Algorithm 1 / Table 2 interface of the
TARDIS paper). Entities are integer-coded (0..M-1) for speed; the sketch
matrix is a plain (M, d) numpy array updated in place.

Update rule (unit clock step per request, as used for caching in the paper):
    c_t <- sqrt(1-beta) * c_{t-1} + sqrt(beta) * xi_t,   xi_t ~ N(0, I_d)
    s_x <- sqrt(1-alpha) * s_x   + sqrt(alpha) * c_t

beta is the "context speed" (= 1 - e^{-2*lambda*Delta} for clock step Delta=1),
alpha is the sketch learning rate.
"""

import numpy as np

try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False


if _HAVE_NUMBA:
    @njit(cache=True)
    def _tardis_run_numba(seq, sketches, initialized, context, alpha, beta, seed):
        np.random.seed(seed)
        d = sketches.shape[1]
        sqrt_1m_beta = np.sqrt(1.0 - beta)
        sqrt_beta = np.sqrt(beta)
        sqrt_1m_alpha = np.sqrt(1.0 - alpha)
        sqrt_alpha = np.sqrt(alpha)
        n = seq.shape[0]
        for i in range(n):
            noise = np.random.standard_normal(d)
            context = sqrt_1m_beta * context + sqrt_beta * noise
            x = seq[i]
            if not initialized[x]:
                sketches[x, :] = np.random.standard_normal(d)
                initialized[x] = True
            sketches[x, :] = sqrt_1m_alpha * sketches[x, :] + sqrt_alpha * context
        return context


class TardisSketch:
    def __init__(self, num_entities, d=8, alpha=0.2, beta=None, lam=0.05, seed=0):
        """
        num_entities: size of the (pre-factorized) entity id space.
        d: sketch dimension.
        alpha: learning rate (Eq. 4 default 0.2).
        beta: context speed per clock tick; if None, derived from lam via
              beta = 1 - exp(-2*lam) (unit clock step, Eq. 3 default lam=0.05).
        """
        self.d = d
        self.alpha = float(alpha)
        self.beta = float(beta) if beta is not None else 1.0 - np.exp(-2.0 * lam)
        self.rng = np.random.default_rng(seed)

        self.context = self.rng.standard_normal(d)
        self.sketches = self.rng.standard_normal((num_entities, d)).astype(np.float64)
        self.initialized = np.zeros(num_entities, dtype=bool)

        self._sqrt_1m_beta = np.sqrt(1.0 - self.beta)
        self._sqrt_beta = np.sqrt(self.beta)
        self._sqrt_1m_alpha = np.sqrt(1.0 - self.alpha)
        self._sqrt_alpha = np.sqrt(self.alpha)

    def advance(self, steps=1):
        """S.advance(): move the shared context forward by `steps` clock ticks."""
        if steps == 1:
            noise = self.rng.standard_normal(self.d)
            self.context = self._sqrt_1m_beta * self.context + self._sqrt_beta * noise
        else:
            for _ in range(steps):
                self.advance(1)

    def update(self, entity_id):
        """S.update(x): pull entity's sketch toward the current context."""
        if not self.initialized[entity_id]:
            self.sketches[entity_id] = self.rng.standard_normal(self.d)
            self.initialized[entity_id] = True
        self.sketches[entity_id] = (self._sqrt_1m_alpha * self.sketches[entity_id]
                                     + self._sqrt_alpha * self.context)

    def similarity(self, x, y):
        """Cosine similarity between entities x and y."""
        sx, sy = self.sketches[x], self.sketches[y]
        nx, ny = np.linalg.norm(sx), np.linalg.norm(sy)
        if nx == 0 or ny == 0:
            return 0.0
        return float(np.dot(sx, sy) / (nx * ny))

    def similarity_batch(self, xs, ys):
        """Vectorized cosine similarity for parallel arrays of entity ids."""
        sx = self.sketches[xs]
        sy = self.sketches[ys]
        nx = np.linalg.norm(sx, axis=1)
        ny = np.linalg.norm(sy, axis=1)
        denom = nx * ny
        out = np.zeros(len(xs))
        mask = denom > 0
        out[mask] = np.einsum('ij,ij->i', sx[mask], sy[mask]) / denom[mask]
        return out

    def run_on_sequence(self, seq, log_every=None, log_fn=print):
        """
        Feed an integer-coded request sequence through the sketch:
        one clock advance + one entity update per event (the caching-use-case
        convention from the paper). Returns self for chaining.
        """
        n = len(seq)
        for i in range(n):
            self.advance()
            self.update(seq[i])
            if log_every and (i + 1) % log_every == 0:
                log_fn(f'  TARDIS: processed {i + 1}/{n} events')
        return self

    def run_fast(self, seq, seed=0):
        """
        Numba-accelerated version of run_on_sequence for large traces
        (millions of events). `seq` must be a numpy int64 array of
        pre-factorized entity codes in [0, num_entities). Falls back to
        the pure-Python loop if numba is unavailable.
        """
        seq = np.ascontiguousarray(seq, dtype=np.int64)
        if _HAVE_NUMBA:
            self.context = _tardis_run_numba(
                seq, self.sketches, self.initialized, self.context,
                self.alpha, self.beta, seed)
        else:
            self.run_on_sequence(seq)
        return self


def default_lambda_from_gap(gap, theta):
    """Eq. 3: lambda = -log(theta) / gap."""
    return -np.log(theta) / gap


def default_alpha_from_horizon(m, xi):
    """Eq. 4: alpha = 1 - xi^(2/m)."""
    return 1.0 - xi ** (2.0 / m)
