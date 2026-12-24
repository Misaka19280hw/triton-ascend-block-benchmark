"""Benchmark verified multi-program launch contracts. Use device Duration, compare all buffers to F1."""
from pathlib import Path
import sys, os, json, hashlib, importlib, traceback, math, csv, gc, random, time, subprocess
from statistics import median
from collections import defaultdict
REFS = set()

def sha(b):
    return hashlib.sha256(b.encode() if isinstance(b, str) else b).hexdigest()

def read(p):
    return json.loads(Path(p).read_bytes())

def save(p, data):
    q = Path(p + '.tmp')
    q.write_text(json.dumps(data, indent=1, allow_nan=False, default=str))
    q.replace(p)
cfg = read('config.json')
name = sys.argv[1]
seed = int(sys.argv[2])
names = sys.argv[3:]
out = Path(name)
out.mkdir()
card = os.environ['ASCEND_RT_VISIBLE_DEVICES']
assert card.isdecimal()
mode = os.environ['EXPERIMENT']
baseline_only = cfg['baseline_only']
correctness_only = cfg['correctness_only']
report = dict(mode=mode, card=card, seed=seed, complete=False, cases={}, samples=[], order=[], script=sha(Path(__file__).read_bytes()), baseline_only=baseline_only, correctness_only=correctness_only)

def dump():
    save(str(out / 'report.json'), report)

def query(kind):
    s = subprocess.check_output(['npu-smi', 'info', '-t', kind, '-i', card], text=True, timeout=15)
    return {l.partition(':')[0].strip(): l.partition(':')[2].strip() for l in s.splitlines() if ':' in l}

def check_device(stage):
    for i in range(48 if stage != 'post' else 1):
        h = query('health')
        assert h['Health Status'] == 'OK', h
        u = query('usages')
        load = [int(u[k]) for k in ('NPU Utilization(%)', 'Aivector Usage Rate(%)', 'HBM Usage Rate(%)', 'HBM Bandwidth Usage Rate(%)')]
        if max(load[:2]) <= 20 and load[2] < 60:
            break
        if stage != 'post':
            time.sleep(2)
    report['samples'].append(dict(stage=stage, load=load, health=h['Health Status'], t=time.time()))
    dump()
    if stage != 'post':
        assert max(load[:2]) <= 20 and load[2] < 60, load
    return max(load[:2]) <= 20 and load[2] < 60
