
"""Schedule the frozen study across independent Colab runtimes."""
import sys
import os
import time
import subprocess
import signal
import concurrent.futures
from pathlib import Path
import study as st

GRID = ("interpolation", "diffusion", "mean", "knn", "ccr", "regressor", "ae", "vae")
CORE = ("entry50", "block10", "block50", "block90", "blackout50")
SEEDS = (17, 29, 43)
BRANCH = {5: ("23A", ("24C","24D","24E","24F")), 10: ("23B", ("24A","25A"))}

def plan(lane):
    grid = [(d,p+str(r)) for d in ("ptbxl","gas") for p in ("entry","block","blackout") for r in (50,10,90,30,70)]
    sim = [(d,p+str(r)) for d in ("gaussian","mixture","student_t") for p in ("entry","block","blackout") for r in (50,10,90)]
    if lane <= 4:
        for d,case in grid[lane-1::4]:
            yield d,17,"grid",case,GRID
        for d,case in sim[lane-1::4]:
            yield d,17,"controlled",case,("interpolation","diffusion","exact")
    core = [(s,c) for c in ("block50","entry50","blackout50","block10","block90") for s in SEEDS]
    for d in ("ptbxl","gas"):
        for owner,(s,c) in zip((1,2,3,4,5,6,7,8,9,10,5,6,7,8,9),core):
            if owner == lane:
                yield d,s,"core",c,GRID+("csdi",)
    if lane <= 4:
        for d,case in sim[lane-1::4]:
            yield d,17,"controlled",case,tuple(m for m in GRID if m not in ("diffusion","interpolation"))+("csdi",)
    else:
        for s,d,case in [(s,d,c) for s in SEEDS[1:] for d,c in sim][lane-5::6]:
            yield d,s,"controlled",case,GRID+("csdi","exact")

def verify_design(q, jobs):
    st.check(q["grid_n"] == 256 and q["core_n"] == 512 and q["draws"] == 39, "Design changed.")
    for d, seed, part, case, methods in jobs:
        st.check(seed in q["seeds"][d] and case in (q["core"] if part == "core" else q["cases"][d])
                 and set(methods) <= set(q["rows"][part]), "Job is not in the locked design.")

def calculate(jobs, note, run):
    current = None
    start = time.monotonic()
    for i, (d, seed, part, case, methods) in enumerate(jobs, 1):
        print(f"{run['action']} | {i}/{len(jobs)} | {d} {part} {case} seed {seed}")
        if d != current:
            x, g, masks = st.heldout(d)
            current = d
        n = 256 if part == "grid" else 512
        m = masks[case][:n]
        mask_hash = st.digest(m)
        for method in methods:
            print(f"Checking or computing {method} | {d} {part} {case} s{seed}")
            st.evaluate(d, seed, part, case, method, x[:n], g[:n], m)
            v = st.read_score(d, seed, part, case, method)
            st.check(v["tag"]["mask_hash"] == mask_hash, "Incorrect mask.")
        run["verified_rows"] += len(methods)
        st.save(note, run)
        print(f"{run['action']} | {run['verified_rows']}/{run['expected_rows']} rows verified | {(time.monotonic()-start)/60:.1f} min")
        if part == "grid" and i < len(jobs) and jobs[i][2] != "grid":
            print("Measured grid finished for this lane. S7 can read the completed rows.")

def execute(action, cpu=False):
    env = dict(os.environ)
    if cpu:
        env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    print(f"Starting original notebook action {action}.")
    child = subprocess.Popen([sys.executable, "-u", "study.py", action], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in child.stdout:
            print(f"[{action}] {line}", end="", flush=True)
        st.check(child.wait() == 0, f"{action} stopped. Check the first error and resume this lane.")
        st.done(action)
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()

def main(action):
    st.ready(True)
    st.consent()
    for tag in ("19", "20", "21"):
        st.done(tag)
    q = st.locked()
    lane = int(action[1:])
    jobs = list(plan(lane))
    verify_design(q, jobs)
    note = Path(os.environ["RUN_NOTE"])
    run = dict(action=action, release=st.VERSION, worker=st.file_hash(Path(__file__)), started=st.stamp(),
               lock=st.file_hash(st.ROOT / "protocol/lock.json"), verified_rows=0,
               sampler=q["selection"]["benchmark"], jobs=jobs, expected_rows=sum(len(t[-1]) for t in jobs))
    st.save(note, run)
    print(f"{action} | {run['expected_rows']} rows | locked sampler {run['sampler']} | {st.ROOT}")
    pending=[]
    if lane in BRANCH:
        first, pending = BRANCH[lane]
        st.done(first)
        if first == "23A" or q["selection"]["ecg_extension"]:
            print(f"{first} verified. Concurrent CPU tasks: {pending}.")
        else:
            print("The approved design excludes measured ECG sensitivity.")
            pending=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        cpu = [pool.submit(execute, key, True) for key in pending]
        calculate(jobs, note, run)
        if cpu:
            print(f"{action} | Benchmark scores complete. Checking CPU analyses.")
        for task in cpu:
            task.result()
    run["finished"] = st.stamp()
    st.save(note, run)
    print(f"{action} complete | {run['verified_rows']} verified scores | {note}")

if __name__ == "__main__":
    main(sys.argv[1])
