import subprocess

def run(cmd):
    print("\n$ " + cmd)
    out = subprocess.check_output(cmd, shell=True, text=True)
    print(out.strip())

if __name__ == "__main__":
    run("mpirun -np 4 python ring_async.py")
    run("mpirun -np 4 python ring_prequest.py")
    run("mpirun -np 2 python cg_sync.py")
    run("mpirun -np 2 python cg_async.py")
