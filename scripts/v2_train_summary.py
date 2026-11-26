"""Verify V2 source files and tabulate pre-imputation train-only summaries with pandas."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pandas as pd

from medical_expert.data.loaders import load_cleveland_v2, load_pima


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_MANIFEST = ROOT / "manifests/t03_dataset_metadata.json"
DEFAULT_SPLIT_MANIFEST = ROOT / "manifests/t04_split_manifest.json"
DEFAULT_OUT_DIR = ROOT / "docs/v2/artifacts"

LABEL_NAMES = {0: "negative", 1: "positive"}
LABEL_COLUMNS = [
    "dataset",
    "split",
    "schema_version",
    "source_file",
    "source_release",
    "source_sha256",
    "manifest_ref",
    "seed",
    "n_source_rows",
    "n_source_cols",
    "n_features",
    "n_train",
    "label",
    "label_name",
    "count",
    "proportion",
]
MISSING_COLUMNS = [
    "dataset",
    "split",
    "stage",
    "schema_version",
    "source_file",
    "source_release",
    "source_sha256",
    "manifest_ref",
    "seed",
    "feature",
    "source_column",
    "unit",
    "zero_sentinel_as_missing",
    "n_source_rows",
    "n_source_cols",
    "n_features",
    "n_train",
    "n_non_missing",
    "n_missing",
    "n_native_missing",
    "n_zero_sentinel",
    "missing_rate",
]


def _load_pima_raw(path):
    """Load Pima preserving raw zeros so native missing and 0-sentinels separate cleanly."""
    return load_pima(path, convert_zero_sentinels=False)


DATASET_SPECS = {
    "cleveland": {
        "loader": load_cleveland_v2,
        "raw_loader": None,
        "schema_version": "v2",
        "canonical_file": "processed.cleveland.data",
        "expected_features": ["age", "bp", "chol", "thalach"],
        "zero_sentinel_features": frozenset(),
        "description": "UCI Heart Disease #45 processed.cleveland.data",
    },
    "pima": {
        "loader": load_pima,
        "raw_loader": _load_pima_raw,
        "schema_version": "v1",
        "canonical_file": "diabetes.arff",
        "expected_features": ["glucose", "bmi", "age"],
        "zero_sentinel_features": frozenset({"glucose", "bmi"}),
        "description": "OpenML #37 diabetes.arff",
    },
}


def _sha256_file(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _read_json_object(path, label):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{label} manifest must be a JSON object: {path}")
    return data


def _require_id_list(value, context):
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"{context} must be a list of non-empty string IDs")
    return value


def _manifest_ref(path):
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.name


def verify_source_sha256(
    dataset,
    loader_metadata,
    t03_entry,
    t04_entry,
    *,
    require_verified_release=True,
):
    """Verify source SHA-256 against loader release hash, T03 metadata, and T04 split manifest."""
    actual = loader_metadata["source"]["sha256"]
    release_expected = loader_metadata["source"]["verified_sha256"]

    if not isinstance(t03_entry, dict):
        raise ValueError(f"{dataset}: T03 metadata manifest entry must be a JSON object")
    if "dataset" in t03_entry and t03_entry["dataset"] != dataset:
        raise ValueError(
            f"{dataset}: T03 metadata manifest dataset mismatch ({t03_entry['dataset']})"
        )
    t03_source = t03_entry.get("source")
    if not isinstance(t03_source, dict) or not isinstance(t03_source.get("sha256"), str) or not t03_source["sha256"]:
        raise ValueError(f"{dataset}: T03 metadata manifest missing string source.sha256")
    t03_sha256 = t03_source["sha256"]
    t03_verified_sha256 = t03_source.get("verified_sha256", t03_sha256)
    if not isinstance(t03_verified_sha256, str) or not t03_verified_sha256:
        raise ValueError(f"{dataset}: T03 metadata manifest has invalid source.verified_sha256")

    if not isinstance(t04_entry, dict):
        raise ValueError(f"{dataset}: T04 split manifest entry must be a JSON object")
    t04_sha256 = t04_entry.get("source_sha256")
    if not isinstance(t04_sha256, str) or not t04_sha256:
        raise ValueError(f"{dataset}: T04 split manifest missing string source_sha256")

    if actual != t03_sha256 or actual != t03_verified_sha256:
        raise ValueError(
            f"{dataset}: source SHA-256 {actual} does not match T03 metadata manifest "
            f"(sha256={t03_sha256}, verified_sha256={t03_verified_sha256})"
        )
    if actual != t04_sha256:
        raise ValueError(
            f"{dataset}: source SHA-256 {actual} does not match T04 split manifest ({t04_sha256})"
        )
    if require_verified_release and not loader_metadata["source"]["matches_verified_release"]:
        raise ValueError(
            f"{dataset}: source SHA-256 {actual} does not match verified release ({release_expected})"
        )

    return {
        "sha256": actual,
        "t03_metadata_sha256": t03_sha256,
        "t04_split_manifest_sha256": t04_sha256,
        "verified_release_sha256": release_expected,
        "matches_t03_metadata": actual == t03_sha256 and actual == t03_verified_sha256,
        "matches_t04_split_manifest": actual == t04_sha256,
        "matches_verified_release": bool(loader_metadata["source"]["matches_verified_release"]),
    }


def _validate_split_manifest(dataset, samples, loader_metadata, split_entry, expected_features):
    """Validate split IDs and CV folds without inspecting holdout features or labels."""
    if not isinstance(split_entry, dict):
        raise ValueError(f"{dataset}: split manifest entry must be a JSON object")
    if split_entry.get("dataset") != dataset:
        raise ValueError(f"{dataset}: split manifest dataset mismatch ({split_entry.get('dataset')})")

    loaded_features = loader_metadata["feature_order"]
    if loaded_features != expected_features:
        raise ValueError(
            f"{dataset}: unexpected loaded feature order {loaded_features} != {expected_features}"
        )

    manifest_features = split_entry.get("feature_order")
    if (
        not isinstance(manifest_features, list)
        or not manifest_features
        or not all(isinstance(name, str) and name for name in manifest_features)
    ):
        raise ValueError(f"{dataset}: split manifest missing feature_order")
    if dataset == "cleveland":
        if loaded_features[: len(manifest_features)] != manifest_features:
            raise ValueError(
                f"{dataset}: V2 feature order {loaded_features} does not extend manifest "
                f"feature order {manifest_features}"
            )
    elif loaded_features != manifest_features:
        raise ValueError(
            f"{dataset}: feature order {loaded_features} does not match manifest {manifest_features}"
        )

    sample_ids = [sample.sample_id for sample in samples]
    sample_id_set = set(sample_ids)
    if len(sample_ids) != len(sample_id_set):
        raise ValueError(f"{dataset}: duplicate sample IDs in loaded source")

    train_ids = _require_id_list(split_entry.get("train_ids"), f"{dataset}: split manifest train_ids")
    test_ids = _require_id_list(split_entry.get("test_ids"), f"{dataset}: split manifest test_ids")
    if not train_ids:
        raise ValueError(f"{dataset}: train_ids must be non-empty")

    train_set = set(train_ids)
    test_set = set(test_ids)
    if len(train_set) != len(train_ids) or len(test_set) != len(test_ids):
        raise ValueError(f"{dataset}: duplicate IDs found in split manifest")
    if train_set & test_set:
        raise ValueError(f"{dataset}: split manifest train_ids and test_ids overlap")
    if (train_set | test_set) != sample_id_set:
        raise ValueError(f"{dataset}: split manifest IDs do not partition loaded source")

    if "seed" not in split_entry or isinstance(split_entry["seed"], bool) or not isinstance(split_entry["seed"], int):
        raise ValueError(f"{dataset}: split manifest must specify an integer seed")

    folds = split_entry.get("folds")
    if (
        not isinstance(folds, list)
        or not all(isinstance(fold, dict) for fold in folds)
        or not all(
            isinstance(fold.get("fold"), int) and not isinstance(fold.get("fold"), bool)
            for fold in folds
        )
        or [fold.get("fold") for fold in folds] != list(range(1, 6))
    ):
        raise ValueError(f"{dataset}: expected five CV folds numbered 1..5 in split manifest")
    validation_counts = Counter()
    for fold in folds:
        fold_num = fold["fold"]
        fold_train = _require_id_list(
            fold.get("train_ids"), f"{dataset}: fold {fold_num} train_ids"
        )
        fold_val = _require_id_list(
            fold.get("validation_ids"), f"{dataset}: fold {fold_num} validation_ids"
        )
        fold_train_set = set(fold_train)
        fold_val_set = set(fold_val)
        if (
            len(fold_train_set) != len(fold_train)
            or len(fold_val_set) != len(fold_val)
            or fold_train_set & fold_val_set
            or (fold_train_set | fold_val_set) & test_set
            or (fold_train_set | fold_val_set) != train_set
        ):
            raise ValueError(
                f"{dataset}: fold {fold_num} does not cleanly partition train_ids"
            )
        validation_counts.update(fold_val)
    if validation_counts != dict.fromkeys(train_set, 1):
        raise ValueError(f"{dataset}: CV folds must cover every train ID exactly once")


def summarize_dataset(
    dataset,
    path,
    *,
    metadata_manifest_path=DEFAULT_METADATA_MANIFEST,
    split_manifest_path=DEFAULT_SPLIT_MANIFEST,
    require_verified_release=True,
):
    """Verify source and produce pre-imputation train-only summary and pandas tables."""
    if dataset not in DATASET_SPECS:
        raise ValueError(f"unsupported dataset: {dataset}")
    spec = DATASET_SPECS[dataset]
    source_path = Path(path)

    t03_manifest = _read_json_object(metadata_manifest_path, "T03 metadata")
    t04_manifest = _read_json_object(split_manifest_path, "T04 split")
    if dataset not in t03_manifest:
        raise ValueError(f"{dataset}: missing from T03 metadata manifest {metadata_manifest_path}")
    if dataset not in t04_manifest:
        raise ValueError(f"{dataset}: missing from T04 split manifest {split_manifest_path}")
    t03_entry = t03_manifest[dataset]
    t04_entry = t04_manifest[dataset]

    samples, loader_metadata = spec["loader"](source_path)
    sha_verification = verify_source_sha256(
        dataset,
        loader_metadata,
        t03_entry,
        t04_entry,
        require_verified_release=require_verified_release,
    )
    _validate_split_manifest(
        dataset,
        samples,
        loader_metadata,
        t04_entry,
        spec["expected_features"],
    )

    # Filter strictly to train_ids from the manifest before building any pandas DataFrame.
    by_id = {sample.sample_id: sample for sample in samples}
    train_ids = t04_entry["train_ids"]
    train_samples = [by_id[sample_id] for sample_id in train_ids]
    feature_order = list(loader_metadata["feature_order"])
    train_df = pd.DataFrame(
        [{"sample_id": s.sample_id, "y": int(s.y), **s.features} for s in train_samples],
        columns=["sample_id", "y", *feature_order],
    )

    source_sha256 = sha_verification["sha256"]
    raw_train_df = None
    if spec["raw_loader"] is not None:
        raw_samples, raw_metadata = spec["raw_loader"](source_path)
        if raw_metadata["source"]["sha256"] != source_sha256:
            raise ValueError(f"{dataset}: source file changed during read (SHA-256 mismatch)")
        raw_by_id = {sample.sample_id: sample for sample in raw_samples}
        if set(raw_by_id) != set(by_id):
            raise ValueError(f"{dataset}: raw loader sample IDs diverged from primary loader")
        raw_train_samples = [raw_by_id[sample_id] for sample_id in train_ids]
        raw_train_df = pd.DataFrame(
            [{"sample_id": s.sample_id, **s.features} for s in raw_train_samples],
            columns=["sample_id", *feature_order],
        )

    n_train = int(len(train_df))
    n_source_rows = int(loader_metadata["raw_rows"])
    n_source_cols = int(len(loader_metadata["source_columns"]))
    n_features = int(len(feature_order))
    source_file = (
        spec["canonical_file"]
        if sha_verification["matches_verified_release"]
        else source_path.name
    )
    source_release = loader_metadata["source"]["release"]
    manifest_ref = _manifest_ref(split_manifest_path)
    seed = int(t04_entry["seed"])

    label_counts_series = (
        train_df.groupby("y", sort=True)["sample_id"]
        .count()
        .reindex([0, 1], fill_value=0)
    )
    label_rows = []
    label_counts_dict = {}
    label_proportions_dict = {}
    for label in (0, 1):
        count = int(label_counts_series.loc[label])
        proportion = round(count / n_train, 6)
        label_counts_dict[str(label)] = count
        label_proportions_dict[str(label)] = proportion
        label_rows.append(
            {
                "dataset": dataset,
                "split": "train",
                "schema_version": spec["schema_version"],
                "source_file": source_file,
                "source_release": source_release,
                "source_sha256": source_sha256,
                "manifest_ref": manifest_ref,
                "seed": seed,
                "n_source_rows": n_source_rows,
                "n_source_cols": n_source_cols,
                "n_features": n_features,
                "n_train": n_train,
                "label": label,
                "label_name": LABEL_NAMES[label],
                "count": count,
                "proportion": proportion,
            }
        )
    if sum(label_counts_dict.values()) != n_train:
        raise ValueError(f"{dataset}: train label counts do not sum to n_train ({n_train})")
    labels_df = pd.DataFrame(label_rows, columns=LABEL_COLUMNS)

    missing_series = train_df[feature_order].isna().sum()
    non_missing_series = train_df[feature_order].notna().sum()
    missing_rows = []
    missing_by_feature = {}
    for feature in feature_order:
        n_missing = int(missing_series.loc[feature])
        n_non_missing = int(non_missing_series.loc[feature])
        uses_zero_sentinel = feature in spec["zero_sentinel_features"]
        if uses_zero_sentinel and raw_train_df is not None:
            n_native_missing = int(raw_train_df[feature].isna().sum())
            n_zero_sentinel = int((raw_train_df[feature] == 0).sum())
        else:
            n_native_missing = n_missing
            n_zero_sentinel = 0
        if n_missing + n_non_missing != n_train:
            raise ValueError(f"{dataset}.{feature}: missing + non_missing != n_train")
        if n_native_missing + n_zero_sentinel != n_missing:
            raise ValueError(f"{dataset}.{feature}: native_missing + zero_sentinel != n_missing")

        missing_rate = round(n_missing / n_train, 6)
        source_column = loader_metadata["feature_sources"][feature]
        unit = loader_metadata["feature_units"][feature]
        row = {
            "dataset": dataset,
            "split": "train",
            "stage": "pre_imputation",
            "schema_version": spec["schema_version"],
            "source_file": source_file,
            "source_release": source_release,
            "source_sha256": source_sha256,
            "manifest_ref": manifest_ref,
            "seed": seed,
            "feature": feature,
            "source_column": source_column,
            "unit": unit,
            "zero_sentinel_as_missing": uses_zero_sentinel,
            "n_source_rows": n_source_rows,
            "n_source_cols": n_source_cols,
            "n_features": n_features,
            "n_train": n_train,
            "n_non_missing": n_non_missing,
            "n_missing": n_missing,
            "n_native_missing": n_native_missing,
            "n_zero_sentinel": n_zero_sentinel,
            "missing_rate": missing_rate,
        }
        missing_rows.append(row)
        missing_by_feature[feature] = {
            "source_column": source_column,
            "unit": unit,
            "zero_sentinel_as_missing": uses_zero_sentinel,
            "n_train": n_train,
            "n_non_missing": n_non_missing,
            "n_missing": n_missing,
            "n_native_missing": n_native_missing,
            "n_zero_sentinel": n_zero_sentinel,
            "missing_rate": missing_rate,
        }
    missing_df = pd.DataFrame(missing_rows, columns=MISSING_COLUMNS)

    dataset_summary = {
        "dataset": dataset,
        "schema_version": spec["schema_version"],
        "split": "train",
        "stage": "pre_imputation",
        "seed": seed,
        "n_folds": len(t04_entry["folds"]),
        "manifest_ref": manifest_ref,
        "source": {
            "file": source_file,
            "release": source_release,
            "record_url": loader_metadata["source"]["record_url"],
            "download_url": loader_metadata["source"]["download_url"],
            "license": loader_metadata["source"]["license"],
            "terms_status": loader_metadata["source"]["terms_status"],
            **sha_verification,
        },
        "feature_order": feature_order,
        "feature_sources": loader_metadata["feature_sources"],
        "feature_units": loader_metadata["feature_units"],
        "n_source_rows": n_source_rows,
        "n_source_cols": n_source_cols,
        "n_deduplicated_samples": int(loader_metadata["n_samples"]),
        "duplicate_rows": int(loader_metadata["duplicate_rows"]),
        "n_features": n_features,
        "n_train": n_train,
        "denominator": n_train,
        "label_counts": label_counts_dict,
        "label_proportions": label_proportions_dict,
        "missing_before_imputation": missing_by_feature,
    }
    return dataset_summary, labels_df, missing_df


def generate_train_summary(
    dataset_paths,
    *,
    out_dir,
    metadata_manifest_path=DEFAULT_METADATA_MANIFEST,
    split_manifest_path=DEFAULT_SPLIT_MANIFEST,
    require_verified_release=True,
):
    """Run train-only summary for provided datasets and write deterministic JSON/CSV outputs."""
    if not dataset_paths:
        raise ValueError("provide at least one dataset path")

    ordered_names = tuple(DATASET_SPECS.keys())
    unknown = set(dataset_paths) - set(ordered_names)
    if unknown:
        raise ValueError(f"unsupported dataset(s): {', '.join(sorted(unknown))}")

    summaries = {}
    label_frames = []
    missing_frames = []
    pending_datasets = []

    for name in ordered_names:
        path = dataset_paths.get(name)
        if path is None:
            pending_datasets.append(name)
            continue
        dataset_summary, labels_df, missing_df = summarize_dataset(
            name,
            path,
            metadata_manifest_path=metadata_manifest_path,
            split_manifest_path=split_manifest_path,
            require_verified_release=require_verified_release,
        )
        summaries[name] = dataset_summary
        label_frames.append(labels_df)
        missing_frames.append(missing_df)

    if not summaries:
        raise ValueError("provide at least one non-null dataset path")

    combined_labels = pd.concat(label_frames, ignore_index=True)
    combined_missing = pd.concat(missing_frames, ignore_index=True)

    payload = {
        "task": "V2-01",
        "split": "train",
        "stage": "pre_imputation",
        "manifests": {
            "metadata_manifest": _manifest_ref(metadata_manifest_path),
            "metadata_manifest_sha256": _sha256_file(metadata_manifest_path),
            "split_manifest": _manifest_ref(split_manifest_path),
            "split_manifest_sha256": _sha256_file(split_manifest_path),
        },
        "pending_datasets": pending_datasets,
        "datasets": summaries,
        "outputs": {
            "summary_json": "v2_train_summary.json",
            "labels_csv": "v2_train_labels.csv",
            "missing_csv": "v2_train_missing.csv",
        },
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "v2_train_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    combined_labels.to_csv(
        out_path / "v2_train_labels.csv",
        index=False,
        na_rep="",
        lineterminator="\n",
    )
    combined_missing.to_csv(
        out_path / "v2_train_missing.csv",
        index=False,
        na_rep="",
        lineterminator="\n",
    )
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, spec in DATASET_SPECS.items():
        parser.add_argument(f"--{name}", type=Path, help=spec["description"])
    parser.add_argument(
        "--metadata-manifest",
        type=Path,
        default=DEFAULT_METADATA_MANIFEST,
        help="Path to T03 dataset metadata manifest JSON",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_SPLIT_MANIFEST,
        help="Path to T04 split manifest JSON",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for v2_train_summary.json, v2_train_labels.csv, v2_train_missing.csv",
    )
    args = parser.parse_args(argv)

    provided = {
        name: getattr(args, name)
        for name in DATASET_SPECS
        if getattr(args, name) is not None
    }
    if not provided:
        parser.error("provide at least one of --cleveland or --pima")

    try:
        payload = generate_train_summary(
            provided,
            out_dir=args.out_dir,
            metadata_manifest_path=args.metadata_manifest,
            split_manifest_path=args.split_manifest,
            require_verified_release=True,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    for name, info in payload["datasets"].items():
        counts = info["label_counts"]
        missing_text = ", ".join(
            f"{feat}={stats['n_missing']}/{stats['n_train']}"
            + (
                f" (native={stats['n_native_missing']}, zero_sentinel={stats['n_zero_sentinel']})"
                if stats["zero_sentinel_as_missing"]
                else ""
            )
            for feat, stats in info["missing_before_imputation"].items()
        )
        print(
            f"[{name}] SHA-256 verified ({info['source']['sha256']}) | "
            f"source={info['n_source_rows']}x{info['n_source_cols']} | "
            f"train={info['n_train']}x{info['n_features']} | "
            f"labels: 0={counts['0']}, 1={counts['1']} | "
            f"missing(pre-imputation): {missing_text}"
        )
    for pending in payload["pending_datasets"]:
        print(f"[{pending}] pending (source file not provided)")
    print(f"Wrote artifacts to {args.out_dir}")


if __name__ == "__main__":
    main()
