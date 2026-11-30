"""Compare three PCA axes and triplets of original features on locked development rows."""

import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np

from medical_expert.data.ckd import CKD_COLUMNS, CKD_NOMINAL, CKD_NUMERIC_CATEGORIES
from medical_expert.data.ilpd import ILPD_COLUMNS
from medical_expert.data.loaders import CLEVELAND_COLUMNS, PIMA_COLUMNS
from scripts.train import manifests

# Raw column names and a priori categories. Numeric codes here are categories.
# Each original variable has unit total variance after block scaling.
SCHEMAS = {
    'cleveland': (CLEVELAND_COLUMNS, ('age', 'trestbps', 'chol'), {
        'sex': (0, 1), 'cp': (1, 2, 3, 4), 'fbs': (0, 1), 'restecg': (0, 1, 2),
        'exang': (0, 1), 'slope': (1, 2, 3), 'thal': (3, 6, 7),
    }),
    'pima': (PIMA_COLUMNS, ('plas', 'mass', 'age'), {}),
    'ilpd': (ILPD_COLUMNS, ('TB', 'ALB', 'Age'), {'Gender': ('Female', 'Male')}),
    'ckd': (CKD_COLUMNS, ('sc', 'bp', 'age'), {**CKD_NOMINAL, **CKD_NUMERIC_CATEGORIES}),
}
PIMA_MISSING_ZEROS = {'plas', 'pres', 'skin', 'insu', 'mass'}


def development_data(path, dataset, split):
    columns, _, categories = SCHEMAS[dataset]
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != split['source_sha256']:
        raise ValueError(f'{dataset}: checksum mismatch')
    # The original loaders assign IDs by 1-based data row before deduplication.
    # The manifest already excludes duplicates. Parse features only for train IDs.
    lines = iter(io.StringIO(raw.decode('utf-8-sig')))
    if dataset == 'pima':
        for line in lines:
            if line.strip().lower() == '@data':
                break
    if dataset == 'ckd' and tuple(next(csv.reader([next(lines)]))) != columns:
        raise ValueError('unexpected CKD header')
    ids = split['train_ids']
    allowed = set(ids)
    if len(ids) != len(allowed) or allowed.intersection(split['test_ids']):
        raise ValueError('bad train partition')
    cases = {}
    records = (line for line in lines if line.strip() and not line.lstrip().startswith('%'))
    for number, line in enumerate(records, 1):
        key = f'{dataset}:{number:04d}'
        if key not in allowed:
            continue
        row = next(csv.reader([line], strict=True))
        if len(row) != len(columns):
            raise ValueError(f'{dataset}: unexpected column count')
        values = []
        for name, token in zip(columns[:-1], row[:-1], strict=True):
            value = token.strip()
            if value in ('', '?', 'NaN'):
                values.append(None)
                continue
            levels = categories.get(name)
            if levels is None or not isinstance(levels[0], str):
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f'{dataset}: invalid number for {name}')
            if levels is not None and value not in levels:
                raise ValueError(f'{dataset}: unknown category for {name}')
            if dataset == 'pima' and name in PIMA_MISSING_ZEROS and value == 0:
                value = None
            values.append(value)
        cases[key] = values
    if cases.keys() != allowed:
        raise ValueError(f'{dataset}: missing manifest IDs')
    return np.array([cases[key] for key in ids], dtype=object)


def encode(rows, fit_rows, names, categories):
    """Fit imputation, centering and block scaling on the specified indices only."""
    blocks, indices = [], []
    width = 0
    for name, column in zip(names, rows.T, strict=True):
        levels = categories.get(name)
        if levels is None:
            values = column.astype(float)
            median = np.nanmedian(values[fit_rows])
            block = np.where(np.isnan(values), median, values)[:, None]
        else:
            counts = [np.count_nonzero(column[fit_rows] == level) for level in levels]
            if max(counts) == 0:
                raise ValueError(f'{name}: no observed training category')
            mode = levels[int(np.argmax(counts))]
            values = np.array([mode if value is None else value for value in column])
            block = (values[:, None] == np.asarray(levels)[None, :]).astype(float)
        block = block - block[fit_rows].mean(axis=0)
        scale = np.sqrt(np.mean(np.sum(block[fit_rows] ** 2, axis=1)))
        if not np.isfinite(scale) or scale == 0:
            raise ValueError(f'{name}: undefined scale on train')
        blocks.append(block / scale)
        indices.append(np.arange(width, width + block.shape[1]))
        width += block.shape[1]
    return np.column_stack(blocks), indices


def pca(matrix):
    _, singular, vectors = np.linalg.svd(matrix, full_matrices=False)
    shares = singular ** 2 / np.sum(singular ** 2)
    return shares[:3], vectors[:3]


def reconstruct(train, validation, selected):
    """Fit a rank-at-most-three least squares decoder from the selected columns."""
    u, s, vt = np.linalg.svd(train[:, selected], full_matrices=False)
    keep = s > s[0] * max(train[:, selected].shape) * np.finfo(float).eps
    # In orthonormal coordinates the best rank-3 fit is the truncated SVD.
    target = u[:, keep].T @ train
    if keep.sum() > 3:
        _, _, basis = np.linalg.svd(target, full_matrices=False)
        target = (target @ basis[:3].T) @ basis[:3]
    decoder = (vt[keep].T / s[keep]) @ target
    return validation[:, selected] @ decoder


def analyze(dataset, path, split):
    raw_columns, current, categories = SCHEMAS[dataset]
    names = list(raw_columns[:-1])
    rows = development_data(path, dataset, split)
    full, blocks = encode(rows, np.arange(len(rows)), names, categories)
    pc_shares, axes = pca(full)
    weights = np.sum(pc_shares[:, None] * axes ** 2, axis=0)
    # Relative share of the variance carried by PC1..3, grouped by raw feature.
    contribution = np.array([weights[b].sum() for b in blocks]) / pc_shares.sum()
    order = np.argsort(-contribution, kind='stable')
    top_fields = tuple(names[i] for i in order[:3])
    triplets = list(itertools.combinations(range(len(names)), 3))
    id_index = {sample_id: i for i, sample_id in enumerate(split['train_ids'])}
    folds = split['folds']
    squared_errors = np.empty((len(triplets), len(folds)))
    total_variance, pc_errors, counts = [], [], np.zeros(len(rows), dtype=int)
    for j, fold in enumerate(folds):
        train_idx = [id_index[key] for key in fold['train_ids']]
        val_idx = [id_index[key] for key in fold['validation_ids']]
        if sorted(train_idx + val_idx) != list(range(len(rows))):
            raise ValueError('fold must partition development data')
        counts[val_idx] += 1
        x, groups = encode(rows, train_idx, names, categories)
        train, val = x[train_idx], x[val_idx]
        _, basis = pca(train)
        pc_errors.append(np.sum((val - (val @ basis.T) @ basis) ** 2))
        total_variance.append(np.sum(val ** 2))
        for i, triplet in enumerate(triplets):
            selected = np.concatenate([groups[k] for k in triplet])
            estimate = reconstruct(train, val, selected)
            squared_errors[i, j] = np.sum((val - estimate) ** 2)
    if np.any(counts != 1) or len(folds) != 5:
        raise ValueError('expected one validation reconstruction per development case')
    pooled = 1 - squared_errors.sum(axis=1) / sum(total_variance)
    fold_scores = 1 - squared_errors / np.asarray(total_variance)
    ranks = []
    for rank, i in enumerate(np.argsort(-pooled, kind='stable'), 1):
        ranks.append(dict(dataset=dataset, rank=rank, features='|'.join(names[k] for k in triplets[i]),
                          reconstruction_oof=float(pooled[i]),
                          fold_mean=float(fold_scores[i].mean()),
                          **{f'fold_{j+1}': float(v) for j, v in enumerate(fold_scores[i])}))

    def find_triplet(features):
        return next(r for r in ranks if set(r['features'].split('|')) == set(features))

    summary = dict(
        train_n=len(rows), raw_feature_n=len(names), encoded_width=full.shape[1],
        source_sha256=split['source_sha256'], triplet_n=len(ranks),
        missing_before_imputation={name: sum(v is None for v in col) for name, col in zip(names, rows.T)},
        pc_shares_train=pc_shares.tolist(), pc3_total_train=float(sum(pc_shares)),
        pc3_reconstruction_oof=float(1 - sum(pc_errors) / sum(total_variance)),
        oof_denominator_by_fold=[float(v) for v in total_variance],
        raw_feature_contribution_to_pc3={names[i]: float(contribution[i]) for i in order},
        pca_top_three=list(top_fields), pca_top_triplet=find_triplet(top_fields),
        best_triplet=ranks[0], current_triplet=find_triplet(current),
        best_by_equal_fold_mean=max(ranks, key=lambda row: row['fold_mean']),
    )
    return summary, ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dataset in SCHEMAS:
        parser.add_argument(f'--{dataset}', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    splits = manifests()
    results, rankings = {}, []
    for dataset in SCHEMAS:
        results[dataset], rows = analyze(dataset, getattr(args, dataset), splits[dataset])
        rankings.extend(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    with (args.output / 'triplets.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rankings[0]))
        writer.writeheader()
        writer.writerows(rankings)


if __name__ == '__main__':
    main()
