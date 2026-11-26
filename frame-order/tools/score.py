import json, sys, subprocess
key = json.load(open(sys.argv[1] + ".key.json"))
out = subprocess.run(["python3", "order.py", sys.argv[1]], capture_output=True, text=True).stdout.split()
assert sorted(out) == sorted(key), "not a permutation"
pos = {f: i for i, f in enumerate(key)}
p = [pos[f] for f in out]
fwd = sum(1 for a, b in zip(p, p[1:]) if b == a + 1) / (len(p) - 1)
bwd = sum(1 for a, b in zip(p, p[1:]) if b == a - 1) / (len(p) - 1)
print(f"{sys.argv[1]}: adjacent-correct fwd={fwd:.3f} bwd={bwd:.3f} direction={'forward' if p[0] < p[-1] else 'REVERSED'}")
