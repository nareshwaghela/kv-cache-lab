"""Qwen2.5-7B-Instruct dense FP16 KV budget and Linux allocation probe."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

MIB = 1024**2
LAYERS, HEADS, WIDTH = 28, 4, 128
PER_TOKEN = 2 * LAYERS * HEADS * WIDTH * 2


def slots(lengths, shared=0):
    if not lengths or min(lengths) <= 0 or not 0 <= shared <= min(lengths):
        raise ValueError("Need positive lengths and a prefix within every sequence")
    return sum(lengths) - shared * (len(lengths) - 1)


def rss():
    for line in Path('/proc/self/smaps_rollup').read_text().splitlines():
        if line.startswith('Rss:'):
            return int(line.split()[1]) / 1024
    raise RuntimeError('Linux RSS unavailable')


def probe(tokens):
    import numpy as np
    if not 1 <= tokens <= 32768:
        raise ValueError("Probe supports 1 to 32768 total slots")
    rss()
    before = rss()
    cache = np.empty((2, LAYERS, HEADS, tokens, WIDTH), dtype=np.float16)
    cache.fill(1)
    after = rss()
    assert cache.nbytes == tokens * PER_TOKEN
    print(f"{after - before:.3f}")


def sweep():
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['tokens_each', 'sessions', 'shared', 'trial', 'payload_mib', 'rss_delta_mib'])
    for n, sessions, prefix in [(2048,1,0), (4096,1,0), (8192,1,0),
                                (16384,1,0), (8192,2,0), (8192,2,6144), (32768,1,0)]:
        count = slots([n] * sessions, prefix)
        for trial in range(1, 4):
            delta = subprocess.check_output(
                [sys.executable, __file__, '--probe', str(count)], text=True)
            out.writerow([n, sessions, prefix, trial, count * PER_TOKEN / MIB, delta.strip()])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--probe', type=int, help='touch this many slots on Linux')
    mode.add_argument('--sweep', action='store_true', help='requires about 2 GiB free RAM')
    p.add_argument('--lengths', type=int, nargs='+', default=[8192])
    p.add_argument('--shared', type=int, default=0, help='physically reused prefix tokens')
    p.add_argument('--budget', type=int, help='MiB available to KV only')
    args = p.parse_args()
    if args.probe is not None:
        probe(args.probe)
    elif args.sweep:
        sweep()
    else:
        try:
            count = slots(args.lengths, args.shared)
        except ValueError as exc:
            p.error(str(exc))
        used = count * PER_TOKEN / MIB
        print(f"{count} slots, {used:.3f} MiB FP16 KV")
        if args.budget is not None:
            if args.budget < 0:
                p.error('budget must be nonnegative')
            print(f"{args.budget - used:+.3f} MiB remaining")
