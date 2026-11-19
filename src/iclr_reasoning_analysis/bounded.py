"""Run one fixed local analysis command under the established resource guard."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import sys

from src.iclr_semantic.bounded_evaluate import run_bounded


def command(mode):
    if mode not in ('evaluation', 'verify'):
        raise ValueError('Unknown fixed local analysis mode')
    return [sys.executable, '-m', 'src.iclr_reasoning_analysis.' + mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['evaluation', 'verify'])
    args = parser.parse_args()
    result = run_bounded(command(args.mode), max_seconds=21600, memory_bytes=6 * 2**30)
    print(json.dumps({'guard_result': asdict(result)}), flush=True)
    raise SystemExit(result.exit_code)


if __name__ == '__main__':
    main()
