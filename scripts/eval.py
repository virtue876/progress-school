#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path
import yaml


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='Path to eval YAML config')
    ap.add_argument('--set', action='append', default=[], help='Override config: key=value')
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text()) or {}

    for kv in args.set:
        if '=' not in kv:
            raise ValueError(f'Bad override: {kv}, expected key=value')
        k, v = kv.split('=', 1)
        cfg[k] = v

    typ = cfg.get('type')
    if typ == 'plot_task_degradation':
        cmd = [
            'python', 'script/plot_task_degradation_grid.py',
            '--metrics_root', cfg.get('metrics_root', 'outputs/metrics'),
            '--datasets', cfg.get('datasets', 'weather,ETTm2'),
            '--models', cfg.get('models', 'transformer_my3b,saits_my'),
            '--groups', cfg.get('groups', 'base,b,c'),
            '--out_png', cfg.get('out_png', 'outputs/figs/task_degradation_2x2.png'),
            '--title', cfg.get('title', ''),
        ]
        print('[RUN]', ' '.join(cmd))
        subprocess.run(cmd, check=True)
    else:
        raise ValueError(f'Unknown eval type: {typ}')


if __name__ == '__main__':
    main()
