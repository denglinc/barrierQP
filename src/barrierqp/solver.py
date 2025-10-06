"""Mehrotra predictor-corrector primal-dual interior-point solver for dense convex QPs."""

from typing import Any, NamedTuple, Optional, Tuple

import jax

jax.config.update("jax_enable_x64", True)  # Must precede array creation: f32 masks KKT tolerances.

import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve

TAU = 0.99  # fixed fraction-to-boundary damping for accepted steps


class Problem(NamedTuple):
    """Dense QP data for min_x 0.5 x^T P x + q^T x s.t. A x = b, G x <= h."""

    P: jax.Array  # shape (n, n), symmetric positive definite
    q: jax.Array  # shape (n,)
    A: jax.Array  # shape (m_eq, n), m_eq >= 0
    b: jax.Array  # shape (m_eq,)
    G: jax.Array  # shape (m_in, n), m_in >= 0
    h: jax.Array  # shape (m_in,)


class State(NamedTuple):
    """Primal-dual iterate pytree carried across lax.while_loop."""

    x: jax.Array  # shape (n,)
    y: jax.Array  # shape (m_eq,)
    z: jax.Array  # shape (m_in,)
    s: jax.Array  # shape (m_in,)
    converged: jax.Array  # bool, shape ()
    iteration: jax.Array  # int, shape (); equals KKT factorization count


class Result(NamedTuple):
    """Terminal primal-dual solution, solver status, and factorization/solve ledger."""

    x: jax.Array  # shape (n,)
    y: jax.Array  # shape (m_eq,)
    z: jax.Array  # shape (m_in,)
    s: jax.Array  # shape (m_in,)
    status: str  # "solved" | "max_iter" | "numerical_error" | "invalid_problem"
    iterations: int
    factorizations: int  # = iterations on barrier path; 1 for equality-only direct solve
    newton_solves: int   # = 2 * iterations on barrier path; 1 for equality-only direct solve


def inf_norm(v: jax.Array) -> jax.Array:
    """Evaluates ||v||_inf with 0.0 on empty vectors, shape () -> shape ()."""
    return jnp.max(jnp.abs(v), initial=0.0)


def init_state(problem: Problem) -> State:
    """Unit interior start (x, y, z, s) = (0, 0, 1, 1)."""
    n, m_eq, m_in = problem.q.shape[0], problem.b.shape[0], problem.h.shape[0]
    return State(
        x=jnp.zeros(n),
        y=jnp.zeros(m_eq),
        z=jnp.ones(m_in),
        s=jnp.ones(m_in),
        converged=jnp.asarray(False),
        iteration=jnp.asarray(0),
    )


def init_mehrotra(problem: Problem) -> State:
    """
    CVXOPT least-squares KKT cold start solving [[P + G^T G, A^T], [A, 0]] [x0; y0] = [-q + G^T h; b]
    Args:
        - problem: QP data with P shape (n, n), A shape (m_eq, n), G shape (m_in, n)
    Returns:
        - state: strictly interior initial State with s0 > 0, z0 > 0, shape (m_in,)
    """
    _, q, _, b, G, h = problem
    n, m_in = q.shape[0], h.shape[0]
    K0 = form_kkt(problem, jnp.ones(m_in))  # (n + m_eq, n + m_eq)
    rhs0 = jnp.concatenate([-q + G.T @ h, b])  # (n + m_eq,)
    sol0 = lu_solve(lu_factor(K0), rhs0)
    x0, y0 = sol0[:n], sol0[n:]
    z_tilde = G @ x0 - h  # (m_in,)
    s_tilde = -z_tilde
    alpha_p = -jnp.min(s_tilde)
    alpha_d = -jnp.min(z_tilde)
    s0 = jnp.where(alpha_p < 0.0, s_tilde, s_tilde + (1.0 + alpha_p))
    z0 = jnp.where(alpha_d < 0.0, z_tilde, z_tilde + (1.0 + alpha_d))
    return State(
        x=x0,
        y=y0,
        z=z0,
        s=s0,
        converged=jnp.asarray(False),
        iteration=jnp.asarray(0),
    )


def residuals(
    problem: Problem, x: jax.Array, y: jax.Array, z: jax.Array, s: jax.Array
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Evaluates affine KKT residuals and average complementarity mu = s^T z / m_in
    Args:
        - problem: QP data pytree
        - x: primal vector, shape (n,)
        - y: equality multiplier, shape (m_eq,)
        - z: inequality multiplier, shape (m_in,)
        - s: inequality slack, shape (m_in,)
    Returns:
        - r_dual: P x + q + A^T y + G^T z, shape (n,)
        - r_eq: A x - b, shape (m_eq,)
        - r_ineq: G x + s - h, shape (m_in,)
        - mu: duality measure s^T z / m_in, shape ()
    """
    P, q, A, b, G, h = problem
    r_dual = P @ x + q + A.T @ y + G.T @ z
    r_eq = A @ x - b
    r_ineq = G @ x + s - h
    mu = (s @ z) / s.shape[0]
    return r_dual, r_eq, r_ineq, mu


def tolerances(
    problem: Problem,
    x: jax.Array,
    y: jax.Array,
    z: jax.Array,
    s: jax.Array,
    eps_abs: Any,
    eps_rel: Any,
) -> Tuple[jax.Array, jax.Array, jax.Array]:
    """
    Computes data- and iterate-scaled KKT stopping thresholds
    Args:
        - problem: QP data pytree
        - x: primal vector, shape (n,)
        - y: equality multiplier, shape (m_eq,)
        - z: inequality multiplier, shape (m_in,)
        - s: inequality slack, shape (m_in,)
        - eps_abs: absolute tolerance, shape ()
        - eps_rel: relative tolerance, shape ()
    Returns:
        - eps_p: primal feasibility threshold, shape ()
        - eps_d: dual stationarity threshold, shape ()
        - eps_g: complementarity gap threshold, shape ()
    """
    P, q, A, b, G, h = problem
    eps_p = eps_abs + eps_rel * jnp.max(
        jnp.array([inf_norm(A @ x), inf_norm(b), inf_norm(G @ x), inf_norm(s), inf_norm(h)])
    )
    eps_d = eps_abs + eps_rel * jnp.max(
        jnp.array([inf_norm(P @ x), inf_norm(q), inf_norm(A.T @ y), inf_norm(G.T @ z)])
    )
    eps_g = eps_abs + eps_rel * jnp.abs(0.5 * x @ P @ x + q @ x)
    return eps_p, eps_d, eps_g


def stop_test(
    problem: Problem,
    x: jax.Array,
    y: jax.Array,
    z: jax.Array,
    s: jax.Array,
    eps_abs: Any,
    eps_rel: Any,
) -> jax.Array:
    """Checks max(||r_eq||_inf, ||r_ineq||_inf) <= eps_p, ||r_dual||_inf <= eps_d, and s^T z <= eps_g."""
    r_dual, r_eq, r_ineq, _ = residuals(problem, x, y, z, s)
    eps_p, eps_d, eps_g = tolerances(problem, x, y, z, s, eps_abs, eps_rel)
    pres = jnp.maximum(inf_norm(r_eq), inf_norm(r_ineq))
    return (pres <= eps_p) & (inf_norm(r_dual) <= eps_d) & ((s @ z) <= eps_g)


def form_kkt(problem: Problem, D: jax.Array) -> jax.Array:
    """
    Assembles reduced KKT matrix [[P + G^T diag(D) G, A^T], [A, 0]] after eliminating (ds, dz)
    Args:
        - problem: QP data with P shape (n, n), A shape (m_eq, n), G shape (m_in, n)
        - D: barrier spring ratios z / s, shape (m_in,)
    Returns:
        - K: reduced saddle-point matrix, shape (n + m_eq, n + m_eq)
    """
    P, _, A, _, G, _ = problem
    m_eq = A.shape[0]
    top = jnp.concatenate([P + G.T @ (D[:, None] * G), A.T], axis=1)  # (n, n + m_eq)
    bottom = jnp.concatenate([A, jnp.zeros((m_eq, m_eq))], axis=1)  # (m_eq, n + m_eq)
    return jnp.concatenate([top, bottom], axis=0)


def solve_direction(
    K: jax.Array,
    lu: Tuple[jax.Array, jax.Array],
    G: jax.Array,
    z: jax.Array,
    s: jax.Array,
    D: jax.Array,
    r_dual: jax.Array,
    r_eq: jax.Array,
    r_ineq: jax.Array,
    c: jax.Array,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """
    Recovers full primal-dual Newton step for S dz + Z ds = c from pre-factored reduced KKT
    Args:
        - K: reduced KKT matrix, shape (n + m_eq, n + m_eq)
        - lu: LU factors (lu_mat, piv) of K
        - G: inequality matrix, shape (m_in, n)
        - z: inequality multiplier, shape (m_in,)
        - s: inequality slack, shape (m_in,)
        - D: diagonal ratios z / s, shape (m_in,)
        - r_dual: stationarity residual, shape (n,)
        - r_eq: equality residual, shape (m_eq,)
        - r_ineq: inequality slack residual, shape (m_in,)
        - c: complementarity RHS block, shape (m_in,)
    Returns:
        - dx: primal step, shape (n,)
        - dy: equality dual step, shape (m_eq,)
        - dz: inequality dual step, shape (m_in,)
        - ds: slack step, shape (m_in,)
        - lin_res: ||K sol - rhs||_inf of reduced solve, shape ()
    """
    n = r_dual.shape[0]
    w = (c + z * r_ineq) / s  # (m_in,)
    rhs = jnp.concatenate([-r_dual - G.T @ w, -r_eq])  # (n + m_eq,)
    sol = lu_solve(lu, rhs)
    dx, dy = sol[:n], sol[n:]
    dz = D * (G @ dx) + w
    ds = -r_ineq - G @ dx
    lin_res = inf_norm(K @ sol - rhs)
    return dx, dy, dz, ds, lin_res


def fraction_to_boundary(v: jax.Array, dv: jax.Array, tau: Any) -> jax.Array:
    """
    Computes min(1, tau * min_{dv_i < 0} (-v_i / dv_i)) keeping v + alpha * dv > 0
    Args:
        - v: positive cone vector, shape (m_in,)
        - dv: search direction, shape (m_in,)
        - tau: fraction-to-boundary safety factor in (0, 1], shape ()
    Returns:
        - alpha: admissible step length in (0, 1], shape ()
    """
    ratios = jnp.where(dv < 0, -v / dv, jnp.inf)
    return jnp.minimum(1.0, tau * jnp.min(ratios))


def step(
    problem: Problem,
    state: State,
    eps_abs: Any,
    eps_rel: Any,
    common_step: Any = False,
) -> State:
    """
    Executes one Mehrotra predictor-corrector step (1 KKT factorization, 2 back-solves)
    Note: When common_step is False, separate (alpha_p, alpha_d) steps are taken; when True,
          alpha_p = alpha_d eliminates the (alpha_p - alpha_d) P dx coupling in r_dual^+.
    Args:
        - problem: QP data pytree
        - state: current interior State
        - eps_abs: absolute stopping tolerance, shape ()
        - eps_rel: relative stopping tolerance, shape ()
        - common_step: whether to enforce equal primal and dual step lengths, shape ()
    Returns:
        - next_state: updated State with iteration + 1
    """
    x, y, z, s = state.x, state.y, state.z, state.s
    m_in = problem.h.shape[0]

    r_dual, r_eq, r_ineq, mu = residuals(problem, x, y, z, s)

    D = z / s  # (m_in,)
    K = form_kkt(problem, D)  # (n + m_eq, n + m_eq)
    lu = lu_factor(K)  # single factorization reused by predictor and corrector

    # 1. Affine predictor: target mu_t = 0, second-order correction = 0
    dx_aff, dy_aff, dz_aff, ds_aff, _ = solve_direction(
        K, lu, problem.G, z, s, D, r_dual, r_eq, r_ineq, -(s * z)
    )
    alpha_aff_p = fraction_to_boundary(s, ds_aff, 1.0)
    alpha_aff_d = fraction_to_boundary(z, dz_aff, 1.0)
    alpha_aff_c = jnp.minimum(alpha_aff_p, alpha_aff_d)
    ap_probe = jnp.where(common_step, alpha_aff_c, alpha_aff_p)
    ad_probe = jnp.where(common_step, alpha_aff_c, alpha_aff_d)

    # Adaptive centering from hypothetical boundary complementarity
    mu_aff = ((s + ap_probe * ds_aff) @ (z + ad_probe * dz_aff)) / m_in
    sigma = jnp.clip((mu_aff / mu) ** 3, 0.0, 1.0)

    # 2. Combined centering + second-order corrector on the same LU factors
    c_corr = -(s * z) + sigma * mu - ds_aff * dz_aff
    dx, dy, dz, ds, _ = solve_direction(
        K, lu, problem.G, z, s, D, r_dual, r_eq, r_ineq, c_corr
    )
    alpha_p = fraction_to_boundary(s, ds, TAU)
    alpha_d = fraction_to_boundary(z, dz, TAU)
    alpha_c = jnp.minimum(alpha_p, alpha_d)
    ap = jnp.where(common_step, alpha_c, alpha_p)
    ad = jnp.where(common_step, alpha_c, alpha_d)

    x_new = x + ap * dx
    s_new = s + ap * ds
    y_new = y + ad * dy
    z_new = z + ad * dz

    done = stop_test(problem, x_new, y_new, z_new, s_new, eps_abs, eps_rel)
    return State(x_new, y_new, z_new, s_new, done, state.iteration + 1)


def _solve_loop(
    problem: Problem,
    state: State,
    eps_abs: float,
    eps_rel: float,
    max_iter: int,
    common_step: bool = False,
) -> State:
    def body(st: State) -> State:
        return step(problem, st, eps_abs, eps_rel, common_step)

    def cond(st: State) -> jax.Array:
        return jnp.logical_and(~st.converged, st.iteration < max_iter)

    return jax.lax.while_loop(cond, body, state)


_solve_loop_jit = jax.jit(_solve_loop)


def _validate(
    problem: Problem,
    eps_abs: float,
    eps_rel: float,
    max_iter: int,
    init: str,
) -> Optional[str]:
    P, q, A, b, G, h = problem
    if q.ndim != 1:
        return "q must be a vector"
    n = q.shape[0]
    if P.shape != (n, n):
        return "P must be square of side len(q)"
    if A.ndim != 2 or A.shape[1] != n:
        return "A must be (m_eq, n)"
    if b.shape != (A.shape[0],):
        return "b must have one entry per equality row"
    if G.ndim != 2 or G.shape[1] != n:
        return "G must be (m_in, n)"
    if h.shape != (G.shape[0],):
        return "h must have one entry per inequality row"
    if not all(bool(jnp.all(jnp.isfinite(v))) for v in problem):
        return "problem data must be finite"
    if not bool(jnp.allclose(P, P.T, rtol=1e-8, atol=1e-12)):
        return "P must be symmetric"
    if not bool(jnp.all(jnp.isfinite(jnp.linalg.cholesky(P)))):
        return "P must be positive definite"
    if not (eps_abs > 0 and eps_rel >= 0 and max_iter >= 1):
        return "eps_abs>0, eps_rel>=0, max_iter>=1 required"
    if init not in ("ones", "mehrotra"):
        return "init must be 'ones' or 'mehrotra'"
    return None


def _direct_solve(
    problem: Problem,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Solves equality-only QP [[P, A^T], [A, 0]] [x; y] = [-q; b] in one factorization."""
    P, q, A, b, _, _ = problem
    n, m_eq = q.shape[0], b.shape[0]
    K = jnp.block([[P, A.T], [A, jnp.zeros((m_eq, m_eq))]])  # (n + m_eq, n + m_eq)
    rhs = jnp.concatenate([-q, b])  # (n + m_eq,)
    sol = lu_solve(lu_factor(K), rhs)
    x, y = sol[:n], sol[n:]
    rel_res = inf_norm(K @ sol - rhs) / (1.0 + inf_norm(rhs))
    return x, y, jnp.zeros(0), jnp.zeros(0), rel_res


def _result(state: State) -> Result:
    iterations = int(state.iteration)
    finite = bool(
        jnp.all(jnp.isfinite(state.x))
        & jnp.all(jnp.isfinite(state.y))
        & jnp.all(jnp.isfinite(state.z))
        & jnp.all(jnp.isfinite(state.s))
    )
    if not finite:
        status = "numerical_error"
    elif bool(state.converged):
        status = "solved"
    else:
        status = "max_iter"
    return Result(
        x=state.x,
        y=state.y,
        z=state.z,
        s=state.s,
        status=status,
        iterations=iterations,
        factorizations=iterations,
        newton_solves=2 * iterations,
    )


class Solver:
    """Host interface around the JIT-compiled Mehrotra predictor-corrector QP loop."""

    def __init__(
        self,
        P: Any,
        q: Any,
        A: Any,
        b: Any,
        G: Any,
        h: Any,
        eps_abs: float = 1e-8,
        eps_rel: float = 1e-8,
        max_iter: int = 50,
        common_step: bool = False,
        init: str = "ones",
    ) -> None:
        """
        Validates dense QP arrays for min_x 0.5 x^T P x + q^T x s.t. A x = b, G x <= h
        Args:
            - P: Hessian matrix (P > 0), shape (n, n)
            - q: linear cost vector, shape (n,)
            - A: equality matrix, shape (m_eq, n)
            - b: equality RHS, shape (m_eq,)
            - G: inequality matrix, shape (m_in, n)
            - h: inequality RHS, shape (m_in,)
            - eps_abs: absolute KKT tolerance
            - eps_rel: relative KKT tolerance
            - max_iter: maximum KKT factorizations
            - common_step: if True, enforce alpha_p = alpha_d to prevent P dx stationarity coupling
            - init: cold-start rule, "ones" ((0, 0, 1, 1)) or "mehrotra" (CVXOPT least-squares shift)
        """
        self.problem = Problem(
            *(jnp.asarray(v, dtype=jnp.float64) for v in (P, q, A, b, G, h))
        )
        self.eps_abs = float(eps_abs)
        self.eps_rel = float(eps_rel)
        self.max_iter = int(max_iter)
        self.common_step = bool(common_step)
        self.init = str(init)
        self._invalid_reason = _validate(
            self.problem, self.eps_abs, self.eps_rel, self.max_iter, self.init
        )

    def _invalid_result(self) -> Result:
        p = self.problem
        n, m_eq, m_in = p.q.shape[0], p.b.shape[0], p.h.shape[0]
        nan = jnp.nan
        return Result(
            x=jnp.full(n, nan),
            y=jnp.full(m_eq, nan),
            z=jnp.full(m_in, nan),
            s=jnp.full(m_in, nan),
            status="invalid_problem",
            iterations=0,
            factorizations=0,
            newton_solves=0,
        )

    def _direct_result(self) -> Result:
        x, y, z, s, rel_res = _direct_solve(self.problem)
        ok = (
            bool(jnp.all(jnp.isfinite(x)))
            and bool(jnp.all(jnp.isfinite(y)))
            and float(rel_res) < 1e-6
        )
        return Result(
            x=x,
            y=y,
            z=z,
            s=s,
            status="solved" if ok else "numerical_error",
            iterations=1,
            factorizations=1,
            newton_solves=1,
        )

    def solve(self) -> Result:
        """Runs the compiled predictor-corrector loop (or single KKT solve if m_in == 0)."""
        if self._invalid_reason is not None:
            return self._invalid_result()
        if self.problem.h.shape[0] == 0:
            return self._direct_result()
        state = (
            init_mehrotra(self.problem)
            if self.init == "mehrotra"
            else init_state(self.problem)
        )
        if not bool(jnp.all(jnp.isfinite(state.x)) & jnp.all(jnp.isfinite(state.y))):
            return Result(
                x=state.x,
                y=state.y,
                z=state.z,
                s=state.s,
                status="numerical_error",
                iterations=0,
                factorizations=0,
                newton_solves=0,
            )
        state = _solve_loop_jit(
            self.problem,
            state,
            self.eps_abs,
            self.eps_rel,
            self.max_iter,
            self.common_step,
        )
        return _result(state)
