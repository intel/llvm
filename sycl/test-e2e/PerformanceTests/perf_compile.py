#!/usr/bin/env python3
"""Times a compiler command and prints a PERF_RESULT line. See README.md.

Usage:
  perf_compile.py --benchmark-name "<name>" [--reps N] [--warmup N] -- <command...>

The command is run warmup + reps times and the wall time of the timed runs is
printed. Exits nonzero if any run fails.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time


def result_line(name, values):
    return "PERF_RESULT " + json.dumps(
        {
            "name": name,
            "unit": "s",
            "value": statistics.median(values),
            "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "reps": len(values),
        }
    )


def main(argv):
    if "--" not in argv:
        sys.exit("perf_compile.py: error: missing '--' before the command")
    split = argv.index("--")
    command = argv[split + 1 :]

    parser = argparse.ArgumentParser(prog="perf_compile.py")
    parser.add_argument("--benchmark-name", required=True)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args(argv[:split])
    if args.reps < 1 or args.warmup < 0 or not command:
        sys.exit(
            "perf_compile.py: error: need --reps >= 1, --warmup >= 0 and a command"
        )

    wall = []
    for i in range(args.warmup + args.reps):
        start = time.perf_counter()
        proc = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        elapsed = time.perf_counter() - start
        if proc.returncode != 0 or (i == 0 and proc.stdout):
            sys.stderr.write(proc.stdout)
        if proc.returncode != 0:
            sys.exit(
                "perf_compile.py: error: command exited with %d: %s"
                % (proc.returncode, " ".join(command))
            )
        if i >= args.warmup:
            wall.append(elapsed)

    print(result_line(args.benchmark_name, wall), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
