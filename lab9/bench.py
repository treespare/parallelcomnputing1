import argparse
import subprocess
import sys

def run(cmd):
    out = subprocess.check_output(cmd, shell=True, text=True)
    return out.strip()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--np", type=int, default=2)
    args = p.parse_args()

    print("=== SEQ ===")
    print(run(f"{sys.executable} ros1_seq.py"))

    print(f"\n=== MPI np={args.np} ===")
    print(run(f"mpirun -np {args.np} python ros1_mpi.py"))
