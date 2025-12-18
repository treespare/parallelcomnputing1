import argparse
import subprocess
import sys
import time

def run_cmd(cmd):
    t0 = time.perf_counter()
    out = subprocess.check_output(cmd, shell=True, text=True)
    t1 = time.perf_counter()
    return out, (t1 - t0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--m", type=int, default=300_000)
    parser.add_argument("--procs", type=int, nargs="+", default=[2,4,8])
    args = parser.parse_args()

    print("=== SEQ ===")
    out, _ = run_cmd(f"{sys.executable} heat_seq.py")
    print(out.strip())

    for p in args.procs:
        print(f"\n=== MPI Scatter/Gather p={p} ===")
        out, _ = run_cmd(f"mpirun -np {p} python heat_mpi_scatter_gather.py")
        print(out.strip())

        print(f"\n=== MPI Sendrecv+Cart p={p} ===")
        out, _ = run_cmd(f"mpirun -np {p} python heat_mpi_sendrecv_cart.py")
        print(out.strip())
