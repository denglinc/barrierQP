# barrierQP

![Four Newton runs against one KKT factorization per step.](assets/predictor_corrector.png)

<p align="center"><sub><em>Four runs on the same regular-octagon QP, from the same centered start, under the
same production stop test. Pure affine Newton reaches the vertex to 5.6 × 10<sup>−17</sup>
and drives the complementarity gap to 1.4 × 10<sup>−42</sup> times its tolerance — yet
never converges across 30 factorizations. Adaptive centering solves it in 9–10
(separate vs. common primal–dual step α); adding Mehrotra's measured second-order
correction solves it in 7, reusing the factorization each predictor step already paid for.</em></sub></p>

`barrierQP` is a compact float64 JAX primal–dual interior-point solver built around one
rule: **the corrector is a second right-hand side, not a second factorization**. Each
barrier iteration LU-factors one reduced KKT matrix and asks it two questions — where
the uncentered affine step would go, and how badly that step's linear model missed the
bilinear product $\Delta s \odot \Delta z$. An $N$-iteration solve performs $N$
factorizations and $2N$ triangular solves.

For the full four-act derivation — equality-QP reduction ladder, predictor–corrector
geometry, barrier ill-conditioning safeguards, and zero-fill LQR Riccati recursion — see
the companion essay
[*Mehrotra’s Predictor–Corrector Interior-Point Method*](https://denglinc.github.io/blog/mehrotra-predictor-corrector-interior-point-method/).

## quick start

[`Predictor-Corrector.ipynb`](Predictor-Corrector.ipynb) is committed with its executed
ledgers, assertions, and both figures on this page. It solves a 2-D pentagon with the
public `Solver`, dissects the four-way octagon ablation above, and measures barrier
stiffness splitting, shifted-QP cold starts, and optimal-control flop scaling.

To run the notebook or local solver benchmark with Python $\ge 3.12$ and
[uv](https://docs.astral.sh/uv/):

```bash
uv run --group demo jupyter lab Predictor-Corrector.ipynb
uv run --group bench python bench.py
```

CPU float64 is canonical; `uv sync --extra cuda` adds the optional CUDA backend.

## the solver

```math
\min_{x \in \mathbb{R}^n} \ \tfrac{1}{2}x^\top P x + q^\top x
\quad\text{s.t.}\quad A x = b,\ \ G x \le h,
```

with $P \succ 0$ and dense. Equality and inequality blocks may have zero rows; with no
inequalities there is no barrier to iterate, and `Solver` returns in one direct KKT
solve.

```python
import barrierqp

solver = barrierqp.Solver(
    P, q, A, b, G, h,
    common_step=False,   # True enforces alpha_p == alpha_d so (alpha_p - alpha_d) P dx vanishes
    init="ones",         # "ones" ((0, 0, 1, 1)) or "mehrotra" (CVXOPT least-squares KKT shift)
)
result = solver.solve()

result.status        # "solved" | "max_iter" | "numerical_error" | "invalid_problem"
result.x, result.y, result.z, result.s
result.iterations, result.factorizations, result.newton_solves
```

`step` is one Mehrotra iteration inside a compiled `jax.lax.while_loop`: `form_kkt`
assembles the condensed saddle-point matrix $P + G^\top \mathrm{diag}(z/s) G$ bordered
by $A$, `lu_factor` factors it once, and `solve_direction` runs twice against that
single factor with $\sigma = (\mu_{\mathrm{aff}}/\mu)^3$ and
$-\Delta s_{\mathrm{aff}} \odot \Delta z_{\mathrm{aff}}$ in between. All of it lives in
[`src/barrierqp/solver.py`](src/barrierqp/solver.py).

## predictor–corrector and step coupling

Complementarity $s \odot z = 0$ is the only nonlinear equation in the KKT system.
Linearizing $(s + \Delta s) \odot (z + \Delta z)$ drops $\Delta s \odot \Delta z$.
Pure affine Newton ($\sigma = 0$, no correction) slams individual $(s_i, z_i)$ pairs
onto the boundary prematurely: centrality degrades to $2.621$ out of $\sqrt{7} \approx 2.646$
and dual stationarity stalls at $44\,\varepsilon_d$ through all 30 factorizations.

Notice also why the orange `centered (separate α)` curve in the middle panel dips six
decades below $\varepsilon_d$ at $k = 5$ and rebounds above $\varepsilon_d$ at $k = 8$:
taking distinct primal and dual step lengths $(\alpha_p, \alpha_d)$ injects
$(\alpha_p - \alpha_d) P \Delta x$ back into $r_{\mathrm{dual}}^+$ whenever one cone
clips before the other. Passing `common_step=True` enforces $\alpha_p = \alpha_d = \alpha$,
restoring exact linear stationarity contraction
$r_{\mathrm{dual}}^+ = (1 - \alpha) r_{\mathrm{dual}}$ (dashed green curve). The
notebook verifies that its `predictor–corrector` ablation reproduces production `step`
to `0.0e+00` across ten float64 iterations.

## conditioning, cold starts, and optimal-control structure

![Active/inactive barrier stiffness split, shifted-QP cold starts, and dense vs. Riccati OCP scaling.](assets/kkt_structure.png)

<p align="center"><sub><em>Left: active octagon rows drive z<sub>i</sub> / s<sub>i</sub> above 10<sup>11</sup> while
inactive rows fall below 10<sup>−11</sup> — a 6.4 × 10<sup>23</sup> diagonal split inside one
reduced KKT matrix. Middle: on an off-origin polytope, Mehrotra's least-squares KKT cold
start cuts outer factorizations from 9 to 6 over (0, 0, 1, 1). Right: across horizon N,
stage-wise LQR Riccati recursion factors the trajectory KKT equations in O(N) rather
than O(N<sup>3</sup>) flops (6216× fewer flops at N = 64).</em></sub></p>

## scope and limitations

- educational reference solver rather than a production package: no homogeneous
  self-dual embedding or infeasibility certificate, no Ruiz equilibration, no dynamic
  regularization or iterative refinement;
- dense, strictly convex QPs ($P \succ 0$, checked by Cholesky at construction) with no
  sparse or stage-wise OCP data structures;
- non-finite iterates return `"numerical_error"` and malformed or non-SPD inputs return
  `"invalid_problem"`; neither is ever reported as `"solved"`.

## companion repositories

This repository is one leg of a three-part convex trajectory-optimization series:

| Repository | Companion Essay | Mathematical Focus |
| :--- | :--- | :--- |
| [`Convexification`](https://github.com/denglinc/Convexification) | [*Convexification in Trajectory Optimization*](https://denglinc.github.io/blog/convexification-in-trajectory-optimization/) | How nonconvex continuous-time maneuvers become QPs & SOCPs (`LCvx` $\to$ `SCvx` $\to$ `CT-SCvx`) |
| **`barrierQP`** | [*Mehrotra’s Predictor–Corrector Interior-Point Method*](https://denglinc.github.io/blog/mehrotra-predictor-corrector-interior-point-method/) | Second-order Newton barrier solves ($5\text{–}15$ KKT factorizations to $10^{-8}$ accuracy) |
| [`splitQP`](https://github.com/denglinc/splitQP) | [*ADMM and Proportional–Integral Projected Gradient*](https://denglinc.github.io/blog/admm-and-pipg/) | Single-Cholesky operator splitting and factorization-free conic `xPIPG` |

## references

- S. Mehrotra, [*On the Implementation of a Primal-Dual Interior Point Method*](https://epubs.siam.org/doi/10.1137/0802028), *SIAM J. Optim.*, 1992.
- S. Boyd and L. Vandenberghe, [*Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf), Cambridge University Press, 2004, Chs. 10–11.
- L. Vandenberghe, [*The CVXOPT Linear and Quadratic Cone Program Solvers*](https://www.seas.ucla.edu/~vandenbe/publications/coneprog.pdf), 2010.
- G. Frison and M. Diehl, [*HPIPM: a high-performance quadratic programming framework for model predictive control*](https://arxiv.org/abs/2003.02547), 2020.
