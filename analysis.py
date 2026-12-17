"""Analyze age-group prediction across sequencing groups in public GEO data."""

import argparse
import csv
import gzip
import hashlib
import json
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import sklearn
import threadpoolctl
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


SOURCES = {
    "GSE113957_fpkm.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE113nnn/GSE113957/suppl/GSE113957_fpkm.txt.gz",
    "GSE113957_family.soft.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE113nnn/GSE113957/soft/GSE113957_family.soft.gz",
    "MetaDataSheet.csv": "https://raw.githubusercontent.com/jasongfleischer/Predicting-age-from-the-transcriptome-of-human-dermal-fibroblasts/master/MetaDataSheet.csv",
}
NEXTSEQ_PLATFORM = "GPL18573"
RANDOM_SPLIT_SEEDS = (12, 34, 56, 78, 90)
SHUFFLE_SEED = 20261209
SHUFFLES = 999
MIN_EXPRESSION = 1.0
MIN_FRACTION = 0.30
REGULARIZATION_C = 0.01
INPUT_ANNOTATION_COLUMNS = 8
AGE_GROUPS = ["Younger adults", "Older adults"]


def source_manifest(directory):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, url in SOURCES.items():
        path = directory / name
        if not path.is_file():
            temporary = path.with_name(path.name + ".part")
            try:
                with urlopen(url, timeout=60) as response:
                    temporary.write_bytes(response.read())
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        manifest[name] = {"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return manifest


def read_geo_samples(path):
    records = []
    sample = None
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            key, delimiter, value = line.rstrip("\n").partition(" = ")
            if not delimiter:
                continue
            if key == "^SAMPLE":
                sample = {"geo_accession": value}
                records.append(sample)
            elif key.startswith("^"):
                sample = None
            elif sample is not None and key in ("!Sample_title", "!Sample_platform_id"):
                sample[key.removeprefix("!Sample_")] = value
            elif sample is not None and key == "!Sample_characteristics_ch1":
                field, separator, content = value.partition(": ")
                if separator:
                    sample[field.casefold()] = content
    return pd.DataFrame(records)


def load_public_inputs(directory):
    matrix_path = directory / "GSE113957_fpkm.txt.gz"
    with gzip.open(matrix_path, "rt", encoding="utf-8", newline="") as source:
        titles = next(csv.reader(source, delimiter="\t"))[INPUT_ANNOTATION_COLUMNS:]
    if len(titles) != len(set(titles)):
        raise ValueError("The expression file contains repeated sample titles.")
    matrix = pd.read_csv(matrix_path, sep="\t", low_memory=False)
    geo = read_geo_samples(directory / "GSE113957_family.soft.gz")
    if not geo["geo_accession"].is_unique or not geo["title"].is_unique or set(titles) != set(geo["title"]):
        raise ValueError("The GEO samples and expression columns must match one-to-one.")
    metadata = geo.set_index("title").loc[titles].reset_index()
    metadata["tracking_id"] = metadata["title"].str.split("_", n=1).str[0]
    authors = pd.read_csv(directory / "MetaDataSheet.csv", dtype={"Tracking ID": str})
    paths = authors.loc[
        authors["Tracking ID"].isin(metadata["tracking_id"]), ["Tracking ID", "Original Name"]
    ].rename(columns={"Tracking ID": "tracking_id", "Original Name": "original_path"})
    metadata = metadata.merge(paths, on="tracking_id", how="left", validate="one_to_one")
    if metadata["title"].tolist() != titles:
        raise ValueError("The file-path join changed expression column order.")
    metadata["sequencing_group"] = (
        metadata["original_path"].str.extract(r"^(\d{6}[-_]SE\d+)/", expand=False)
        .str.replace("_", "-", regex=False)
    )
    if metadata["sequencing_group"].isna().any():
        raise ValueError("At least one matched sample lacks a valid filename group.")

    metadata["disease"] = metadata["disease"].str.casefold().str.strip()
    metadata["healthy"] = metadata["disease"].eq("normal")
    metadata["age_years"] = pd.to_numeric(metadata["age"], errors="coerce")
    healthy = metadata.loc[metadata["healthy"]]
    if healthy[["cell id", "age_years", "platform_id"]].isna().any().any():
        raise ValueError("A healthy donor lacks an official cell ID, age, or sequencing platform.")
    if not healthy["cell id"].is_unique or not healthy["age_years"].mod(1).eq(0).all():
        raise ValueError("Expected healthy donor IDs and whole-year ages to be valid.")
    metadata["age_group"] = "Outside selected age groups"
    metadata.loc[metadata["healthy"] & metadata["age_years"].between(20, 49), "age_group"] = AGE_GROUPS[0]
    metadata.loc[metadata["healthy"] & metadata["age_years"].ge(60), "age_group"] = AGE_GROUPS[1]

    # Missing and non-numeric entries become invalid here, even if pandas inferred object columns.
    values = matrix[titles].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    quality = {
        "expression_rows": len(matrix),
        "matched_samples": len(metadata),
        "apparently_healthy_samples": len(healthy),
        "progeria_samples": int(metadata["disease"].eq("hgps").sum()),
        "duplicate_or_missing_transcript_ids": int(
            (matrix["Transcript ID"].duplicated() | matrix["Transcript ID"].isna()).sum()
        ),
        "missing_or_non_numeric_expression_values": int(np.isnan(values).sum()),
        "infinite_expression_values": int(np.isinf(values).sum()),
        "negative_expression_values": int((values < 0).sum()),
    }
    if any(quality[name] for name in (
        "duplicate_or_missing_transcript_ids", "missing_or_non_numeric_expression_values",
        "infinite_expression_values", "negative_expression_values",
    )):
        raise ValueError(f"Invalid expression records require review before fitting: {quality}")
    autosomal = matrix["chr"].isin({f"chr{number}" for number in range(1, 23)})
    quality["autosomal_transcript_rows"] = int(autosomal.sum())
    return metadata, np.ascontiguousarray(values[autosomal].T), quality


def select_study_cohort(metadata):
    eligible = metadata["age_group"].isin(AGE_GROUPS)
    same_platform = eligible & metadata["platform_id"].eq(NEXTSEQ_PLATFORM)
    candidates = metadata.loc[same_platform]
    counts = pd.crosstab(candidates["sequencing_group"], candidates["age_group"])[AGE_GROUPS]
    mixed = counts.index[counts.gt(0).all(axis=1)]
    selected = same_platform & metadata["sequencing_group"].isin(mixed)
    if (
        int(eligible.sum()), int(same_platform.sum()), len(mixed),
        int((selected & metadata["age_group"].eq(AGE_GROUPS[0])).sum()),
        int((selected & metadata["age_group"].eq(AGE_GROUPS[1])).sum()),
    ) != (101, 90, 4, 26, 22):
        raise ValueError("The cohort differs from the approved 48-donor design. Review the source joins.")
    counts.columns = ["younger_age_20_to_49", "older_age_60_or_above"]
    counts["included_in_main_analysis"] = counts.index.isin(mixed)
    return selected.to_numpy(), counts.reset_index()


def check_sample_profiles(study, expression):
    # Flag unusual summaries for inspection. Flags alone never exclude a donor.
    audit = study[["geo_accession", "age_years", "age_group", "sequencing_group"]].copy()
    audit["average_log2_expression"] = np.log2(1 + expression).mean(axis=1)
    audit["fraction_expressed_above_one"] = (expression > MIN_EXPRESSION).mean(axis=1)
    for metric in ("average_log2_expression", "fraction_expressed_above_one"):
        low, high = audit[metric].quantile([0.25, 0.75])
        width = high - low
        audit[f"{metric}_flag"] = (audit[metric] < low - 1.5 * width) | (audit[metric] > high + 1.5 * width)
    audit["any_profile_flag"] = audit.filter(regex="_flag$").any(axis=1)
    return audit


@dataclass
class PreparedSplit:
    train: np.ndarray
    test: np.ndarray
    train_expression: np.ndarray
    test_expression: np.ndarray
    transcript_count: int


def prepare_split(expression, train, test):
    expressed = (expression[train] > MIN_EXPRESSION).mean(axis=0) >= MIN_FRACTION
    if not expressed.any():
        raise ValueError("No transcripts passed a training split's expression filter.")
    train_log = np.log2(1 + expression[train][:, expressed])
    test_log = np.log2(1 + expression[test][:, expressed])
    scaler = StandardScaler().fit(train_log)
    return PreparedSplit(
        train, test, np.ascontiguousarray(scaler.transform(train_log)),
        np.ascontiguousarray(scaler.transform(test_log)), int(expressed.sum()),
    )


def fit_scores(split, labels):
    model = LogisticRegression(
        solver="liblinear", C=REGULARIZATION_C, class_weight="balanced",
        random_state=0, max_iter=1000,
    )
    model.fit(split.train_expression, labels[split.train])
    return model.decision_function(split.test_expression)


def validate(study, labels, designs):
    prediction_frames = []
    for design, repetition, splits in designs:
        for fold, split in enumerate(splits, 1):
            scores = fit_scores(split, labels)
            records = study.iloc[split.test][["geo_accession", "age_years", "sequencing_group"]].copy()
            records["actual_older"] = labels[split.test]
            records["model_score_toward_older"] = scores
            records["called_older"] = (scores > 0).astype(int)
            records["design"] = design
            records["repetition"] = repetition
            records["fold"] = fold
            records["training_donors"] = len(split.train)
            records["transcripts_kept"] = split.transcript_count
            prediction_frames.append(records)
    return pd.concat(prediction_frames, ignore_index=True)


def classification_metrics(frame):
    younger = frame.loc[frame["actual_older"].eq(0), "called_older"].eq(0)
    older = frame.loc[frame["actual_older"].eq(1), "called_older"].eq(1)
    return {
        "balanced_accuracy": (younger.mean() + older.mean()) / 2,
        "younger_correct": int(younger.sum()), "younger_total": len(younger),
        "older_correct": int(older.sum()), "older_total": len(older),
    }


def balanced_accuracy_table(predictions):
    rows = []
    for design, frame in predictions.groupby("design", sort=False):
        repeats = frame.groupby("repetition")
        if not repeats["geo_accession"].nunique().eq(48).all() or not repeats.size().eq(48).all():
            raise ValueError("Expected exactly one prediction per donor per validation repeat.")
        repeated_scores = [classification_metrics(rep)["balanced_accuracy"] for _, rep in repeats]
        rows.append({
            "design": design, **classification_metrics(frame), "distinct_donors": frame["geo_accession"].nunique(),
            "validation_repetitions": len(repeated_scores),
            "minimum_repetition_score": min(repeated_scores), "maximum_repetition_score": max(repeated_scores),
        })
    return pd.DataFrame(rows)


def paired_ordering(scores, labels):
    gap = scores[labels == 1, None] - scores[labels == 0][None, :]
    return (gap > 0).sum() + (gap == 0).sum() / 2, gap.size


def shuffle_test(study, labels, grouped_splits, observed_predictions):
    rows = []
    for name, group in observed_predictions.groupby("sequencing_group", sort=True):
        older_higher, pairs = paired_ordering(
            group["model_score_toward_older"].to_numpy(), group["actual_older"].to_numpy()
        )
        rows.append({
            "sequencing_group": name, "younger_donors": int(group["actual_older"].eq(0).sum()),
            "older_donors": int(group["actual_older"].eq(1).sum()), "pairs": pairs,
            "older_higher_with_half_credit_for_ties": older_higher, "fraction_older_higher": older_higher / pairs,
        })
    groups = pd.DataFrame(rows)
    pair_total = int(groups["pairs"].sum())
    observed = float(groups["older_higher_with_half_credit_for_ties"].sum()) / pair_total
    if pair_total != 155 or len(groups) != 4 or len(study) != 48:
        raise ValueError("Ranking must use all 155 within-group pairs from the approved cohort.")

    rng = np.random.default_rng(SHUFFLE_SEED)
    null = np.empty(SHUFFLES)
    for index in range(SHUFFLES):
        shuffled = labels.copy()
        for split in grouped_splits:
            shuffled[split.test] = rng.permutation(labels[split.test])
        shuffled_wins = sum(
            paired_ordering(fit_scores(split, shuffled), shuffled[split.test])[0] for split in grouped_splits
        )
        null[index] = shuffled_wins / pair_total
        if (index + 1) % 200 == 0:
            print(f"Completed {index + 1} of {SHUFFLES} within-group shuffles.", flush=True)
    as_high = int((null >= observed).sum())
    report = {
        "donor_pairs": pair_total, "sequencing_groups": len(groups),
        "observed_older_higher_with_half_credit_for_ties": float(groups["older_higher_with_half_credit_for_ties"].sum()),
        "observed_fraction_older_higher": observed, "shuffles": SHUFFLES,
        "shuffle_mean": float(null.mean()), "shuffle_2_5_percentile": float(np.quantile(null, 0.025)),
        "shuffle_97_5_percentile": float(np.quantile(null, 0.975)),
        "shuffle_scores_at_least_observed": as_high, "one_sided_p_value": (as_high + 1) / (SHUFFLES + 1),
    }
    shuffle_scores = pd.DataFrame({"shuffle": np.arange(1, SHUFFLES + 1), "fraction_older_higher": null})
    return groups, shuffle_scores, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    sources = source_manifest(args.data_dir)
    metadata, expression, quality = load_public_inputs(args.data_dir)
    selected, cohort_counts = select_study_cohort(metadata)
    study = metadata.loc[selected].reset_index(drop=True)
    expression = expression[selected]
    labels = study["age_group"].eq(AGE_GROUPS[1]).to_numpy(dtype=int)
    audit = check_sample_profiles(study, expression)
    quality["main_analysis_donors"] = len(study)
    quality["profiles_flagged_for_review"] = int(audit["any_profile_flag"].sum())
    quality["donors_excluded_for_profile_flags"] = 0
    print(f"Verified {len(study)} study donors. {quality['profiles_flagged_for_review']} profiles flagged for review.", flush=True)

    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        grouped_splits = [
            prepare_split(expression, train, test)
            for train, test in LeaveOneGroupOut().split(expression, labels, study["sequencing_group"])
        ]
        designs = []
        for repetition, seed in enumerate(RANDOM_SPLIT_SEEDS, 1):
            splits = StratifiedKFold(4, shuffle=True, random_state=seed).split(expression, labels)
            designs.append(("Random donor splits", repetition, [
                prepare_split(expression, train, test) for train, test in splits
            ]))
        designs.append(("Whole sequencing groups held out", 1, grouped_splits))
        predictions = validate(study, labels, designs)
        metrics = balanced_accuracy_table(predictions)
        observed = predictions.loc[predictions["design"].eq("Whole sequencing groups held out")]
        groups, null, test = shuffle_test(study, labels, grouped_splits, observed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "cohort_by_sequencing_group": cohort_counts, "data_quality_by_donor": audit,
        "held_out_predictions": predictions, "validation_scores": metrics,
        "within_group_ordering": groups, "shuffle_scores": null,
    }.items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")
    report = {
        "public_sources": sources, "data_quality": quality, "within_group_shuffle_test": test,
        "model": {"method": "L2-regularized logistic regression (liblinear)", "C": REGULARIZATION_C,
                  "class_weight": "balanced", "random_split_seeds": RANDOM_SPLIT_SEEDS,
                  "shuffle_seed": SHUFFLE_SEED, "minimum_fpkm": MIN_EXPRESSION,
                  "minimum_training_fraction": MIN_FRACTION},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                     "scikit_learn": sklearn.__version__, "threadpoolctl": threadpoolctl.__version__},
    }
    with (args.output_dir / "analysis_summary.json").open("w", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(metrics.to_string(index=False))
    print(f"Older donor ranked higher in {test['observed_fraction_older_higher']:.1%} of pairs. "
          f"Within-group shuffle p = {test['one_sided_p_value']:.3f}.", flush=True)


if __name__ == "__main__":
    main()
