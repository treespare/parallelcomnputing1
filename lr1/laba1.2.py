from mpi4py import MPI
import numpy as np
import os

TAG_A = 100
TAG_B = 200

def read_in_dat(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, filename), "r", encoding="utf-8") as f:
        parts = f.read().split()
    return int(parts[0]), int(parts[1])

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    if rank == 0:
        M, N = read_in_dat("in.dat")
    else:
        M, N = 0, 0

    M, N = comm.bcast((M, N), root=0)

    if M % size != 0:
        if rank == 0:
            print("Ошибка: M не делится на число процессов")
        return

    local_M = M // size

    if rank == 0:
        A = np.loadtxt(os.path.join(base_dir, "AData.dat")).reshape(M, N)
        x = np.loadtxt(os.path.join(base_dir, "xData.dat")).reshape(N)

        for p in range(1, size):
            comm.Send(A[p*local_M:(p+1)*local_M, :], dest=p, tag=TAG_A)

        A_local = A[:local_M, :]
    else:
        x = np.empty(N)
        A_local = np.empty((local_M, N))
        comm.Recv(A_local, source=0, tag=TAG_A)

    comm.Bcast(x, root=0)

    comm.Barrier()
    t0 = MPI.Wtime()

    b_local = A_local @ x

    comm.Barrier()
    t1 = MPI.Wtime()

    local_time = t1 - t0
    max_time = comm.reduce(local_time, op=MPI.MAX, root=0)

    if rank == 0:
        b = np.empty(M)
        b[:local_M] = b_local

        for p in range(1, size):
            comm.Recv(b[p*local_M:(p+1)*local_M], source=p, tag=TAG_B)

        print(f"[SEND/RECV] size={size}, time={max_time:.6f} s")
        np.savetxt(os.path.join(base_dir, "Results_parallel_sendrecv.dat"), b)
    else:
        comm.Send(b_local, dest=0, tag=TAG_B)

if __name__ == "__main__":
    main()
