![woodbury-swap-core](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/woodbury-swap-core/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/woodbury-swap-core/actions/workflows/tests.yml)

Searching for a good experimental design means judging millions of swaps: would the trial be more precise if these two plots traded treatments? This C++17 header does it with a few table look-ups per swap, about 30 to 120 nanoseconds for 50 to 2000 treatments. Python and R bindings are included.

**[Run it in the browser](https://lunganlungpg.github.io/woodbury-swap-core/)** · [Maths](docs/methods.md)

![Time per swap and progress of a search with 1000 treatments](assets/speed.svg)

## What came out

Time to judge one swap (3 replicates, blocks of 10; NumPy for the first two columns, one computer with two cores):

| Treatments | Invert again | Stored inverse, classical update | This engine | Making the swap |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 0.17 ms | 14 µs | 0.03 µs | 0.03 ms |
| 500 | 12 ms | 0.39 ms | 0.05 µs | 0.7 ms |
| 1000 | 83 ms | 1.7 ms | 0.09 µs | 2.9 ms |
| 2000 | 602 ms | 7.0 ms | 0.12 µs | 16 ms |

Quality of the designs, as a share of an upper bound that no design can pass:

| Treatments | Replicates | Block size | Random | Optimised | Time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 24 | 3 | 6 | 0.935 | 0.967 | below 0.1 s for 20 starts |
| 100 | 3 | 10 | 0.960 | 0.978 | 0.2 s for 20 starts |
| 1000 | 3 | 20 | 0.977 | 0.980 | 14 s, one start |

For very large trials a random resolvable design is already close to the bound. The search pays off most with few treatments, small blocks or correlated errors.

## Quick start

```bash
git clone https://github.com/lunganlungpg/woodbury-swap-core
cd woodbury-swap-core
pip install -e ".[dev]"     # needs a C++17 compiler
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import swapcore as S

rng = np.random.default_rng(1)
design = S.BlockDesign.resolvable(v=100, replicates=3, block_size=10, rng=rng)
design.optimise(evaluations=100_000_000, seed=1)
print(design.layout, design.bound() / design.value)  # layout and efficiency

design.gain(3, 17)  # what would this swap bring?
```

```r
# R CMD INSTALL r
library(swapcore)
x <- swap_design(layout, block, within = replicate)      # treatments 1, ..., v
optimise_design(x)
design_layout(x)
```

```cpp
#include "swapcore/engine.hpp"      // header-only, no dependencies
auto e = swapcore::Engine::blocks(layout, {row, column}, {1.0, 1.0}, replicate, v);
double g = e.gain(i, j);            // O(1)
if (g > 0) e.swap(i, j);            // O((v + blocks)^2)
```

## Which models

| Model | How |
| --- | --- |
| fixed blocks, also of unequal size | `BlockDesign(layout, block)` |
| rows and columns | `BlockDesign(layout, [row, column])` |
| random blocks with a fixed mean | `BlockDesign(layout, block, random_coefficient(ratio, k))` |
| spatial correlation, any mixed model | `KernelDesign(layout, M)` with the kernel $M$ |

## How it works

With $G = (C + \tfrac1v J)^{-1}$ the engine keeps two tables, $B^\top G B$ and $B^\top G^2 B$, where the columns of $B$ are the treatments and the average contents of the blocks. A swap changes $C$ by a matrix of rank two. All numbers in Woodbury's formula are then sums of table entries.

```mermaid
flowchart LR
  A[Layout] --> B[Tables B'GB and B'G²B]
  B -->|look-ups| C[Gain of a swap]
  C -->|best of a batch| D[Make the swap]
  D -->|rank-two update| B
  B --> E[Value and bound]
```

## Limits

- The tables need $2(v + b)^2$ numbers for block designs and $2(v + n)^2$ for `KernelDesign`: 0.1 GB for 2000 treatments in 600 blocks, and the same for 2600 treatments and plots with a kernel.
- Swaps keep the replication. The engine does not change how often a treatment is used.
- The bound is for one fixed block factor. It is not always reachable, so 0.98 can be optimal.

## References

- Bailey, R. A. and Cameron, P. J. (2009). Combinatorics of optimal designs. *Surveys in Combinatorics 2009*, 19–73.
- John, J. A. and Williams, E. R. (1995). *Cyclic and Computer Generated Designs*. Chapman and Hall.
- Nguyen, N.-K. (1994). Construction of optimal block designs by computer. *Technometrics* 36, 300–307.
- Williams, E. R. and Patterson, H. D. (1977). Upper bounds for efficiency factors in block designs. *Australian Journal of Statistics* 19, 194–201. [doi:10.1111/j.1467-842X.1977.tb01086.x](https://doi.org/10.1111/j.1467-842x.1977.tb01086.x)
- Woodbury, M. A. (1950). *Inverting modified matrices*. Memorandum Report 42, Princeton University.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
