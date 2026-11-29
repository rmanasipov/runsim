# JutulDarcy

JutulDarcy.jl -- fully differentiable reservoir simulator written in Julia. Supports automatic differentiation for gradient-based optimization and history matching workflows.

## Links

- [JutulDarcy.jl (GitHub)](https://github.com/sintefmath/JutulDarcy.jl)
- [PyJutulDarcy (PyPI)](https://pypi.org/project/jutuldarcy/)
- [Documentation](https://sintefmath.github.io/JutulDarcy.jl/stable/)
- [Paper (DOI)](https://doi.org/10.1007/s10596-025-10366-6)

## Installation

Two modes available:

```bash
./install.sh                     # Python mode (recommended, pip install jutuldarcy)
./install.sh --julia             # Julia mode (JutulDarcy.jl + juliacall)
./install.sh --both              # Both modes
./install.sh --test              # Install + verify
./install.sh --rebuild           # Force reinstall
```

**Python mode** uses `jutuldarcy` pip package (PyJutulDarcy) -- simplest setup.
**Julia mode** installs Julia + JutulDarcy.jl + juliacall bridge -- full native performance.

The first import installs and precompiles the Julia stack (JutulDarcy.jl,
Jutul.jl, HYPRE, GeoEnergyIO). Expect several minutes, once.

### macOS: duplicate libomp

JutulDarcy pulls in `HYPRE_jll`, whose bundled `libomp` collides with the one
already linked into a Homebrew-installed Julia. Precompilation then aborts with:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
```

`install.sh`, `run.sh` and `runsim/jutuldarcy.py` all set
`KMP_DUPLICATE_LIB_OK=TRUE`, which is the documented workaround. To avoid it
entirely, install Julia from <https://julialang.org/downloads/> (or via
`juliaup`) rather than from Homebrew.

## Running simulations

```bash
./run.sh --test                                              # Quick SPE1 test
./run.sh /path/to/DECK.DATA                                  # Run custom deck
./run.sh --platform Julia /path/to/DECK.DATA                 # Use Julia backend
```

## Usage from runsim

`runsim.jutuldarcy.JutulDarcy` runs decks in process through `juliacall` and
returns results behind the same interface as the OPM Flow wrapper:

```python
from runsim import JutulDarcy

sim = JutulDarcy(quiet=True)
sim.warmup()                                  # compile before timing anything
result = sim.simulate("DECK.DATA", output_dir="./out")

print(result.wall_time, result.n_cells)
print(result.summary().get("FPR")[-1])        # same shape as an OPM Flow result
```

Because it runs in process, the first call in a fresh Python process pays
Julia's JIT cost (10-20 s). `warmup()` moves that outside the timed region.

## Usage in SimulatorWrap

```python
# Python mode (default)
from subsurface.multphaseflow.jutuldarcy import jutuldarcy
sim = jutuldarcy(input_dict=..., platform='Python')

# Julia mode
sim = jutuldarcy(input_dict=..., platform='Julia')
```
