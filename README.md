# Distributed Vector Orthonormalization with MPI

This project uses `mpi4py` and NumPy to compute an orthonormal basis from three distributed vectors with the Modified Gram–Schmidt algorithm.

## What the program does

- Each MPI rank stores a local piece of each vector. Local pieces can have different lengths.
- `Exscan` calculates each rank's starting position without requiring it to know the other ranks' local lengths.
- `Allreduce` combines local dot products to calculate global dot products and vector norms.
- The program constructs three orthonormal vectors and checks their norms and pairwise dot products.

## Requirements

- Python 3
- NumPy
- mpi4py
- An MPI implementation (this project was run with MPICH)

Install the Python packages with:

```bash
python3 -m pip install numpy mpi4py mpich
```

## Run the program

From the repository folder, run:

```bash
mpiexec -n 1 python3 orthogonalize.py
mpiexec -n 3 python3 orthogonalize.py
mpiexec -n 5 python3 orthogonalize.py
```

The program prints the local vector length on each rank. It should report norms close to `1`, pairwise dot products close to `0`, and `Validation: PASS`.

## Main file

- `orthogonalize.py` — creates the distributed vectors, orthonormalizes them, and checks the result.