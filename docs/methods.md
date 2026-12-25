# Methods

## Criterion

$X$ is the $n \times v$ treatment incidence matrix and $C = X^\top M X$ the information matrix with $M\mathbf 1 = 0$. For a connected design $C$ has rank $v-1$, and with $J = \mathbf 1\mathbf 1^\top$

$$G = \left(C + \tfrac1v J\right)^{-1} = C^{+} + \tfrac1v J, \qquad f = \operatorname{tr}(C^{+}) = \operatorname{tr}(G) - 1 .$$

$2f/(v-1)$ is the average variance of a treatment comparison.

**Kernels.** For factors $f = 1, \dots, F$ with averaging projections $P_f$,

$$M = I - \sum_f c_f P_f - \Big(1 - \sum_f c_f\Big)\tfrac1n J .$$

$c = 1$ gives fixed blocks. Two crossed factors with $c = (1,1)$ give rows and columns. For random blocks of $k$ plots with variance ratio $\gamma$, $(I + \gamma ZZ^\top)^{-1} = I - c P$ with $c = k\gamma/(1+k\gamma)$, and removing the fixed mean gives the last term.

## What a swap changes

Plots $i, j$ carry treatments $a \neq b$. Let $u = e_b - e_a$, $w = X^\top M(e_i - e_j)$ and $g = (e_i-e_j)^\top M (e_i - e_j)$. After the swap $X' = X + (e_i - e_j)u^\top$ and

$$C' = C + wu^\top + uw^\top + g\thinspace uu^\top = C + U S_0 U^\top, \quad U = [u\ \ w],\ S_0 = \begin{pmatrix} g & 1\\ 1 & 0\end{pmatrix}, \ S_0^{-1} = \begin{pmatrix} 0 & 1\\ 1 & -g\end{pmatrix}.$$

Woodbury's identity gives $G' = G - GU S U^\top G$ with $S = (S_0^{-1} + U^\top G U)^{-1}$. With $H = G^2$ the gain is

$$f - f' = \operatorname{tr}(S\thinspace U^\top H U) = \frac{\gamma\thinspace h_{uu} - 2\beta\thinspace h_{uw} + \alpha\thinspace h_{ww}}{\alpha\gamma - \beta^2},$$

where $\alpha = u^\top Gu$, $\beta = 1 + u^\top Gw$, $\gamma = w^\top G w - g$ and $h_{xy} = x^\top H y$. Since $\det(C' + \tfrac1vJ)/\det(C + \tfrac1vJ) = \beta^2 - \alpha\gamma$, a swap with $\alpha\gamma - \beta^2 \ge 0$ would disconnect the design and is refused.

## Constant time

For blocks,

$$w = e_a - e_b - \sum_f c_f\thinspace (\bar n_{p_f} - \bar n_{q_f}),$$

where $\bar n_p$ is the vector of average treatment counts in block $p$, and $p_f, q_f$ are the levels of plots $i, j$. So $u$ and $w$ are short combinations of the columns of $B = [\thinspace I_v \mid \bar N\thinspace ]$. The engine stores

$$Q = B^\top G B, \qquad R = B^\top G^2 B,$$

of size $v + b$. Every quadratic form in the gain is then a sum of a few entries: 10 for one block factor. In the kernel version $B = [\thinspace I_v \mid X^\top M\thinspace ]$ and $w$ is the difference of two columns.

## Making a swap

Two things change, $G$ (rank two) and $B' = B + um^\top$, where $m$ has the entries $\pm 1/k$ for the two blocks, or $M_{i\cdot} - M_{j\cdot}$ for a kernel. With $A = U^\top G B$, $E = U^\top H B$ and $T = U^\top H U$:

$$Q \leftarrow Q - A^\top S A, \qquad R \leftarrow R - A^\top S E - E^\top S A + A^\top S T S A,$$

and then for both tables, with $q = u^\top (\cdot) B$ and $\kappa = u^\top(\cdot)u$,

$$Q \leftarrow Q + q m^\top + m q^\top + \kappa\thinspace  m m^\top .$$

All pieces are read from $Q$ and $R$, so a swap costs $O((v+b)^2)$. Rounding errors are cleared by a fresh computation after every 1000 swaps and at the end of a search.

## Search

Random swaps are judged in batches and the best of a batch is made if it helps. After five batches without success all swaps are scanned. The search ends when no single swap helps.

## Upper bound for the efficiency

Consider binary block designs with $r$ replicates and blocks of $k \le v$ plots. The non-zero eigenvalues $\theta_1, \dots, \theta_{v-1}$ of $C$ satisfy

$$\sum \theta_i = \frac{v r (k-1)}{k}, \qquad \sum\theta_i^2 = v\Big(\frac{r(k-1)}{k}\Big)^2 + \frac{1}{k^2}\sum_{a \ne b}\lambda_{ab}^2 .$$

The concurrences $\lambda_{ab}$ are integers with row sums $r(k-1)$, so $\sum\lambda_{ab}^2$ is smallest when they differ by at most one. This gives a lower limit $D$ for the spread $\sum(\theta_i - \bar\theta)^2$. For a fixed sum and spread, $\sum 1/\theta_i$ is smallest when one eigenvalue is large and the others are equal, because $1/\theta$ has a negative third derivative. Hence

$$\operatorname{tr}(C^{+}) \ \ge\ \frac{1}{\bar\theta + \sqrt{\tfrac{q-1}{q}D}} + \frac{q-1}{\bar\theta - \sqrt{\tfrac{D}{q(q-1)}}}, \qquad q = v - 1 .$$

For $D = 0$ this is the bound from the arithmetic and harmonic means, $(v-1)^2/\operatorname{tr}C$, which balanced incomplete block designs reach. `trace_bound` returns that simpler bound for any model, given the trace of the current design.

## Checks

- Gains and values agree with Moore–Penrose inverses for blocks, random blocks, rows and columns, and a spatial kernel, during 200 swaps in C++ and 30 in Python.
- The Fano plane reaches the bound. Full enumeration of a small class never passes it.
- The coefficient for random blocks reproduces $(I + \gamma ZZ^\top)^{-1}$.
- R gives the same value as a direct computation in R.
