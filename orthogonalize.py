from mpi4py import MPI
import numpy as np

def make_test_vectors(comm):
    rank = comm.Get_rank()
    rng = np.random.default_rng(seed=100 + rank)

    # Each process randomly chooses its own local vector length
    n_local = int(rng.integers(50, 200))

    # Exscan computes the total length of all preceding processes
    my_n = np.array([n_local], dtype=np.int64)
    offset = np.zeros(1, dtype=np.int64)
    comm.Exscan(my_n, offset, op=MPI.SUM)

    # Rank 0 has no preceding processes, so its starting offset is 0
    if rank == 0:
        offset[0] = 0

    # Use global positions to generate data for each local vector segment
    x = np.arange(offset[0], offset[0] + n_local, dtype=np.float64)
    v1 = np.ones(n_local, dtype=np.float64)
    v2 = 0.5 * v1 + np.sin(0.1 * x)
    v3 = 0.3 * v1 - 0.6 * v2 + np.cos(0.2 * x)

    return v1, v2, v3
def dist_dot(comm, u_local, v_local):
    local_sum = np.array([np.dot(u_local, v_local)], dtype=np.float64)
    global_sum = np.zeros(1, dtype=np.float64)

    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)
    return float(global_sum[0])


def dist_norm(comm, u_local):
    return float(np.sqrt(dist_dot(comm, u_local, u_local)))

def orthonormalize_three(comm, v1, v2, v3):
    # Copy the inputs so the original vectors remain unchanged
    w1 = v1.copy()
    w2 = v2.copy()
    w3 = v3.copy()

    # Normalize the first vector
    norm1 = dist_norm(comm, w1)
    if norm1 < 1e-12:
        raise ValueError("The first vector has zero norm.")
    q1 = w1 / norm1

    # Remove q1's projection from the second and third vectors
    local_projections = np.array(
        [np.dot(q1, w2), np.dot(q1, w3)],
        dtype=np.float64,
    )
    global_projections = np.zeros(2, dtype=np.float64)
    comm.Allreduce(local_projections, global_projections, op=MPI.SUM)

    w2 -= global_projections[0] * q1
    w3 -= global_projections[1] * q1

    # Normalize the updated second vector
    norm2 = dist_norm(comm, w2)
    if norm2 < 1e-12:
        raise ValueError("The first two vectors are linearly dependent.")
    q2 = w2 / norm2

    # Remove q2's projection from the third vector
    w3 -= dist_dot(comm, q2, w3) * q2

    # Normalize the updated third vector
    norm3 = dist_norm(comm, w3)
    if norm3 < 1e-12:
        raise ValueError("The three vectors are linearly dependent.")
    q3 = w3 / norm3

    return q1, q2, q3


def check_basis(comm, q1, q2, q3):
    rank = comm.Get_rank()

    norms = [
        dist_norm(comm, q1),
        dist_norm(comm, q2),
        dist_norm(comm, q3),
    ]
    dots = [
        dist_dot(comm, q1, q2),
        dist_dot(comm, q1, q3),
        dist_dot(comm, q2, q3),
    ]

    tolerance = 1e-10
    passed = (
        all(abs(value - 1.0) < tolerance for value in norms)
        and all(abs(value) < tolerance for value in dots)
    )

    if rank == 0:
        print(f"Norms (expected near 1): {norms}")
        print(f"Pairwise dot products (expected near 0): {dots}")
        print(f"Validation: {'PASS' if passed else 'FAIL'}")

    return passed


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    v1, v2, v3 = make_test_vectors(comm)
    print(f"Rank {rank}: local vector length = {len(v1)}")

    q1, q2, q3 = orthonormalize_three(comm, v1, v2, v3)
    check_basis(comm, q1, q2, q3)

    if rank == 0:
        print(f"Finished using {size} MPI process(es).")

if __name__ == "__main__":
    main()

