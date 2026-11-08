#!/usr/bin/env python3
"""collect finetune runs into one comparison table.

    python scripts/collect.py z_starter_code/runs
    python scripts/collect.py results --csv part2.csv

validation scores only unless --test. only the knobs that differ are shown.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# provenance, not hyperparameters
SKIP = {'versions', 'preparation', 'split_sha256', 'output_dir', 'targets', 'data', 'device'}

PRIMARY = {'regression': 'macro_ST-RAE', 'classification': 'macro_MCC'}
ASCENDING = {'regression': True, 'classification': False}


def flatten(config, prefix=''):
    """nested config -> {'train.batch_size': 64, ...}"""
    flat = {}
    for key, value in config.items():
        if not prefix and key in SKIP:
            continue
        name = f'{prefix}{key}'
        if isinstance(value, dict):
            flat.update(flatten(value, f'{name}.'))
        else:
            flat[name] = value
    return flat


def load_run(folder):
    """run directory -> flat record, or none if unfinished"""
    try:
        config = json.loads((folder / 'config.json').read_text())
    except (OSError, ValueError):
        return None
    task = config.get('task')
    if task not in PRIMARY:
        return None
    record = flatten(config)
    record['run'] = str(folder)
    for split in ['validation', 'test']:
        path = folder / f'{split}_metrics.json'
        if not path.exists():
            continue
        scores = json.loads(path.read_text())
        record[f'{split}_{PRIMARY[task]}'] = scores.get(PRIMARY[task])
        for target, values in scores.items():  # per-endpoint
            if isinstance(values, dict):
                metric = PRIMARY[task].replace('macro_', '')
                record[f'{split}_{target}'] = values.get(metric)
    if f'validation_{PRIMARY[task]}' not in record:
        return None
    return record


def find_runs(root):
    """all finished runs under root, paths resolved"""
    records, skipped = [], 0
    for config_path in sorted(root.resolve().rglob('config.json')):
        record = load_run(config_path.parent)
        if record is None:
            skipped += 1
        else:
            records.append(record)
    return records, skipped


def comparison_table(records, show_test=False, full=False):
    frame = pd.DataFrame(records)

    metric_columns = [c for c in frame.columns if c.startswith(('validation_', 'test_'))]
    if not show_test:
        metric_columns = [c for c in metric_columns if not c.startswith('test_')]
    if not full:
        metric_columns = [c for c in metric_columns
                          if c.split('_', 1)[1] in PRIMARY.values()]

    setting_columns = [c for c in frame.columns
                       if c not in metric_columns and c != 'run'
                       and not c.startswith(('validation_', 'test_'))]
    varying = [c for c in setting_columns if frame[c].astype(str).nunique() > 1]
    if 'model.name' in frame and 'model.name' not in varying:
        varying = ['model.name'] + varying

    columns = dict.fromkeys(varying + metric_columns + ['run'])
    table = frame[[c for c in columns if c in frame]]
    return table, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('root', type=Path, nargs='?', default=Path('z_starter_code/runs'),
                        help='directory to search (default: z_starter_code/runs)')
    parser.add_argument('--test', action='store_true',
                        help='also show test scores. finetune.py evaluates test every run, so '
                             'they are always there; use this only for the part 5 table, never '
                             'to choose a configuration')
    parser.add_argument('--full', action='store_true', help='per-endpoint scores too')
    parser.add_argument('--csv', type=Path, help='also write the table here')
    args = parser.parse_args()

    if not args.root.exists():
        parser.error(f'No such directory: {args.root}')
    records, skipped = find_runs(args.root)
    if not records:
        print(f'No finished runs under {args.root}')
        if skipped:
            print(f'({skipped} directory/ies had no validation metrics)')
        return

    table, frame = comparison_table(records, args.test, args.full)
    table = table.assign(run=[str(Path(r).relative_to(args.root.resolve()))
                              for r in table['run']])
    for task, group in table.groupby(frame['task'], sort=False):
        primary = f'validation_{PRIMARY[task]}'
        group = group.sort_values(primary, ascending=ASCENDING[task], na_position='last')
        group = group.drop(columns='task', errors='ignore')
        group = group.dropna(axis=1, how='all')  # other task's metrics
        # knobs must vary and be set on every run, else mixed families give a wall of nan
        keep = [c in ('run', 'model.name') or c.startswith(('validation_', 'test_'))
                or (group[c].notna().all() and group[c].astype(str).nunique() > 1)
                for c in group.columns]
        group = group.loc[:, keep]
        better = 'lower is better' if ASCENDING[task] else 'higher is better'
        print(f'\n=== {task} ({len(group)} runs, {PRIMARY[task]}: {better}) ===')
        print(group.to_string(index=False))

    if skipped:
        print(f'\nSkipped {skipped} unfinished run directory/ies.')
    if args.test:
        print('\nTest scores shown. Final comparison only, never for choosing a configuration.')
    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f'\nWrote {args.csv}')


if __name__ == '__main__':
    main()
