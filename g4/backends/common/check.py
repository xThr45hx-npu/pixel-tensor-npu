#!/usr/bin/env python3
"""check.py [--in NAME:TYPE:SHAPE .. --out ..] PROGRAM WORKDIR IN_PREFIX.. : run a finished program through g4run (libnpu_g4 alone) and through every plug-in that is built here,
and compare the results byte for byte. Inputs: IN_PREFIX.in0.bin, IN_PREFIX.in1.bin, ..
A bare .dgc0 needs --in and --out, see wrap.py."""
import glob, os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); args, io = sys.argv[1:], []
while args and args[0] in ("--in", "--out"): io, args = io + args[:2], args[2:]
if len(args) < 3: sys.exit(__doc__)
prog, work, pre = os.path.abspath(args[0]), args[1], args[2:]
os.makedirs(work, exist_ok=True); local = f"{work}/program" + os.path.splitext(prog)[1]
if os.path.abspath(local) != prog:
    if os.path.lexists(local): os.remove(local)
    os.symlink(prog, local)
info = subprocess.run([sys.executable, f"{here}/wrap.py", local, *io, "--onnx", f"{work}/m.onnx", "--mnn", f"{work}/m.mnn", "--pte", f"{work}/m.pte"], check=True, capture_output=True, text=True).stdout
names = [l.split()[1] for l in info.splitlines() if l.startswith("in ")]; print(info, end="")
ways = {"libnpu_g4 alone": lambda i, o: [f"{here}/../../tools/g4run", "-I", i[0][:-len(".in0.bin")], "-o", o, local],
        "ONNX Runtime": lambda i, o: [f"{here}/../onnxruntime/run_onnx", f"{here}/../onnxruntime/libort_npu_g4.so", f"{work}/m.onnx", o] + i,
        "MNN": lambda i, o: [f"{here}/../mnn/run_mnn", f"{here}/../mnn/libmnn_npu_g4.so", f"{work}/m.mnn", o] + [f"{n}={p}" for n, p in zip(names, i)],
        "ExecuTorch": lambda i, o: [f"{here}/../executorch/run_pte", f"{work}/m.pte", o] + i}
bad = 0
for way, cmd in ways.items():
    if not os.path.exists(cmd(["a.in0.bin", "a.in1.bin"], "")[0]): print(f"{way:16} not built, skipped"); continue
    same = 0
    for k, p in enumerate(pre):
        ins = sorted(glob.glob(p + ".in[0-9]*.bin"), key=lambda x: int(x[len(p) + 3:-4])); out = f"{work}/{way.split()[0]}_{k}"; os.makedirs(out, exist_ok=True)
        for f in glob.glob(out + "/*.bin"): os.remove(f)
        r = subprocess.run(cmd(ins, out), capture_output=True, text=True, errors="replace"); res = [open(f, "rb").read() for f in sorted(glob.glob(out + "/*.bin"))]
        if r.returncode or not res: print(f"{way}: failed on {p}\n{(r.stdout + r.stderr)[-600:]}"); bad = 1; break
        if way == "libnpu_g4 alone": ref = globals().setdefault("ref", {}); ref[k] = res
        same += res == ref[k]
    print(f"{way:16} {same} of {len(pre)} the same"); bad |= same != len(pre)
print("different inputs give different results:", len({b"".join(v) for v in ref.values()}), "of", len(pre)); sys.exit(bad)
