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
    v4 = 0.2 * v1 + 0.1 * v2 - 0.4 * v3 + np.sin(0.3 * x)

    return v1, v2, v3, v4



def dist_dot(comm, u_local, v_local):
    local_sum = np.array([np.dot(u_local, v_local)], dtype=np.float64)
    global_sum = np.zeros(1, dtype=np.float64)

    comm.Allreduce(local_sum, global_sum, op=MPI.SUM)
    return float(global_sum[0])


def dist_norm(comm, u_local):
    return float(np.sqrt(dist_dot(comm, u_local, u_local)))

def orthonormalize_vectors(comm, vectors):
    q_vectors = []

    for index, vector in enumerate(vectors):
        work = vector.copy()

        for q in q_vectors:
            work -= dist_dot(comm, q, work) * q

        norm = dist_norm(comm, work)
        if norm < 1e-12:
            raise ValueError(
                f"Vector {index + 1} is linearly dependent on previous vectors."
            )

        q_vectors.append(work / norm)

    return q_vectors


def check_basis(comm, q_vectors):
    rank = comm.Get_rank()

    norms = [dist_norm(comm, q) for q in q_vectors]
    dots = [
        dist_dot(comm, q_vectors[i], q_vectors[j])
        for i in range(len(q_vectors))
        for j in range(i + 1, len(q_vectors))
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

def gather_uneven(comm, local_vec):
    rank = comm.Get_rank()
    size = comm.Get_size()

    local_size = np.array([len(local_vec)], dtype=np.int64)
    counts = np.empty(size, dtype=np.int64) if rank == 0 else None
    comm.Gather(local_size, counts, root=0)

    if rank == 0:
        displacements = np.zeros(size, dtype=np.int64)
        displacements[1:] = np.cumsum(counts[:-1])

        full_vec = np.empty(int(np.sum(counts)), dtype=np.float64)
        receive_buffer = [
            full_vec,
            counts,
            displacements,
            MPI.DOUBLE,
        ]
    else:
        full_vec = None
        receive_buffer = None

    comm.Gatherv(local_vec, receive_buffer, root=0)
    return full_vec


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    vectors = make_test_vectors(comm)
    print(f"Rank {rank}: local vector length = {len(vectors[0])}")

    q_vectors = orthonormalize_vectors(comm, vectors)
    check_basis(comm, q_vectors)
    q1_full = gather_uneven(comm, q_vectors[0])

    if rank == 0:
        print(f"Finished using {size} MPI process(es).")
        print(f"Gathered q1 length on Rank 0: {len(q1_full)}")

if __name__ == "__main__":
    main()

