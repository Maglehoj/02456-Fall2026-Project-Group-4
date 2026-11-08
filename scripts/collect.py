#!/usr/bin/env python3
"""put all our finetune runs into one table so we can compare them.

    python scripts/collect.py z_starter_code/runs
    python scripts/collect.py results --csv part2.csv

shows validation scores only, unless you pass --test. only the settings that
differ between runs are shown, so the table stays readable.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

# these just record how the run was made, they are not settings worth comparing
SKIP = {'versions', 'preparation', 'split_sha256', 'output_dir', 'targets', 'data', 'device'}

PRIMARY = {'regression': 'macro_ST-RAE', 'classification': 'macro_MCC'}
ASCENDING = {'regression': True, 'classification': False}


def flatten(config, prefix=''):
    """flatten the nested config, so train: {batch_size: 64} becomes train.batch_size"""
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
    """read one run folder. returns none if the run never finished."""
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
        for target, values in scores.items():  # also keep the score per enzyme
            if isinstance(values, dict):
                metric = PRIMARY[task].replace('macro_', '')
                record[f'{split}_{target}'] = values.get(metric)
    if f'validation_{PRIMARY[task]}' not in record:
        return None
    return record


def find_runs(root):
    """find every finished run below root"""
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
                        help='folder to search for runs (default: z_starter_code/runs)')
    parser.add_argument('--test', action='store_true',
                        help='also show test scores. finetune.py scores the test split on '
                             'every run, so the numbers are always there. only use this for '
                             'the final part 5 table, never to pick a configuration')
    parser.add_argument('--full', action='store_true', help='show the score for each enzyme too')
    parser.add_argument('--csv', type=Path, help='also save the table to this file')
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
        group = group.dropna(axis=1, how='all')  # empty columns from the other task
        # keep settings that differ and that every run has, else mlp vs lightgbm is all blanks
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
