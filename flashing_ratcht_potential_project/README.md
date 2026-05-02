# Biased Brownian Motion: Particle Separation via Flashing Ratchet

## Project Structure

Each task has its own directory containing:
- A C++ source file (`.cpp`) implementing the simulation
- A Jupyter notebook (`visualize.ipynb`) for plotting the results

## Compilation

All C++ files can be compiled with OpenMP support using:

```bash
g++ -O2 -fopenmp -o sim <source_file>.cpp
```

On macOS with clang, use instead:

```bash
clang++ -O2 -Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include -L$(brew --prefix libomp)/lib -lomp -o sim <source_file>.cpp
```

If neither works, remove the `#pragma omp` directives and `#include <omp.h>` from the source and compile with:

```bash
g++ -O2 -o sim <source_file>.cpp
```

The code will run single-threaded but produce identical results.

## Running

1. Compile the C++ file as above.
2. Run the executable: `./sim`
3. Open the corresponding `visualize.ipynb` and run all cells to generate the plots.

## Requirements

- C++ compiler with C++17 support
- OpenMP (optional, for parallelisation)
- Python 3 with numpy and matplotlib
- Jupyter Notebook