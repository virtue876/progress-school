#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

import yaml


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='Path to YAML config')
    ap.add_argument('--dataset', default='', help='Override dataset in config')
    ap.add_argument('--seeds', default='1,2,3', help='Comma-separated seeds')
    ap.add_argument('--out_root', default='outputs/metrics', help='Root for metrics_out_dir if not set')
    ap.add_argument('--set', action='append', default=[], help='Override config: key=value')
    return ap.parse_args()


def to_str(v):
    if isinstance(v, bool):
        return '1' if v else '0'
    return str(v)


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg = cfg or {}

    # apply overrides
    for kv in args.set:
        if '=' not in kv:
            raise ValueError(f'Bad override: {kv}, expected key=value')
        k, v = kv.split('=', 1)
        # try to cast to float/int if possible
        if v.isdigit():
            v = int(v)
        else:
            try:
                v = float(v)
            except ValueError:
                pass
        cfg[k] = v

    dataset = args.dataset or cfg.get('dataset')
    if not dataset:
        raise ValueError('dataset not set (use --dataset or config dataset)')

    model = cfg.get('model')
    if not model:
        raise ValueError('model not set in config')

    variant = cfg.get('variant', 'run')

    metrics_out_dir = cfg.get('metrics_out_dir')
    if not metrics_out_dir:
        metrics_out_dir = f"{args.out_root}/{dataset}/{model}/{variant}"

    seeds = [s.strip() for s in args.seeds.split(',') if s.strip()]

    base_cmd = ['python', 'train_EN.py', '--dataset', dataset, '--model', model]
    # add config args
    skip_keys = {'dataset', 'model', 'variant', 'metrics_out_dir'}
    for k, v in cfg.items():
        if k in skip_keys:
            continue
        base_cmd += [f'--{k}', to_str(v)]

    # always set metrics_out_dir
    base_cmd += ['--metrics_out_dir', metrics_out_dir]

    for seed in seeds:
        cmd = base_cmd + ['--seed', seed]
        print('[RUN]', ' '.join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
