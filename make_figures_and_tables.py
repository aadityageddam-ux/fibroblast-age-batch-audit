"""Regenerate plots of the four original analysis panels and the report's numeric tables."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from analysis import classification_metrics, read_geo_samples


ROOT = Path(__file__).resolve().parent
BLUE = "#35516f"
ORANGE = "#b76e3d"
GRAY = "#a4acb4"
TEXT = "#232b33"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "axes.edgecolor": GRAY,
    "axes.titleweight": "bold",
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_figure(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def simple_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3)


def validation_designs(predictions, held_out, group_labels, path):
    random_test = set(predictions.loc[
        predictions["design"].eq("Random donor splits")
        & predictions["repetition"].eq(1) & predictions["fold"].eq(1), "geo_accession"
    ])
    example_group = next(group for group, label in group_labels.items() if label == "Group C")
    whole_group_test = set(held_out.loc[held_out["sequencing_group"].eq(example_group), "geo_accession"])
    panels = [("Random donor split", random_test), ("Whole-group holdout", whole_group_test)]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.0), sharey=True)
    y_positions = np.arange(len(group_labels))[::-1]
    for ax, (title, test_ids) in zip(axes, panels):
        for y, (group, label) in zip(y_positions, group_labels.items()):
            donor_ids = sorted(held_out.loc[held_out["sequencing_group"].eq(group), "geo_accession"])
            x_positions = np.arange(len(donor_ids))
            colors = [TEXT if donor in test_ids else "white" for donor in donor_ids]
            ax.scatter(x_positions, [y] * len(donor_ids), marker="s", s=31,
                       facecolors=colors, edgecolors=TEXT, linewidths=0.7)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(-0.5, 19)
        ax.set_ylim(-0.6, len(group_labels) - 0.4)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        ax.spines[:].set_visible(False)
    labels = [f"{label} ({held_out['sequencing_group'].eq(group).sum()})"
              for group, label in group_labels.items()]
    axes[0].set_yticks(y_positions, labels=labels)
    legend = [Line2D([], [], marker="s", linestyle="none", color=TEXT, markerfacecolor="white",
                     label="Training donor", markersize=6),
              Line2D([], [], marker="s", linestyle="none", color=TEXT, markerfacecolor=TEXT,
                     label="Test donor", markersize=6)]
    fig.legend(handles=legend, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Training and test sets by sequencing group", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.80, bottom=0.18, wspace=0.12)
    save_figure(fig, path)


def balanced_accuracy(scores, path):
    labels = ["Random donor splits", "Whole-group holdouts"]
    values = [100 * scores.loc[scores["design"].eq(design), "balanced_accuracy"].iloc[0]
              for design in ["Random donor splits", "Whole sequencing groups held out"]]
    fig, ax = plt.subplots(figsize=(9.1, 2.7))
    bars = ax.barh(labels, values, color=[BLUE, ORANGE], height=0.53)
    ax.bar_label(bars, labels=[f"{value:.1f}%" for value in values], padding=5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_xlabel("Balanced accuracy (%)")
    ax.set_title("Balanced accuracy by validation design", loc="left", pad=12)
    simple_axes(ax)
    ax.tick_params(axis="y", length=0)
    save_figure(fig, path)


def within_group_ranking(ordering, group_labels, path):
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    labels = ordering["sequencing_group"].map(group_labels)
    values = 100 * ordering["fraction_older_higher"]
    y_positions = np.arange(len(ordering))[::-1]
    ax.axvline(50, linestyle="--", color=GRAY, linewidth=1)
    ax.scatter(values, y_positions, color=BLUE, s=43, zorder=3)
    for x, y, row in zip(values, y_positions, ordering.itertuples()):
        ax.annotate(f"{row.older_higher_with_half_credit_for_ties:g}/{row.pairs}",
                    (x, y), xytext=(6, 0), textcoords="offset points", va="center")
    ax.set_yticks(y_positions, labels=labels)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, len(ordering) - 0.5)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_xlabel("Pairs where the older donor scored higher (%)")
    ax.set_title("Within-group ordering of older and younger donors", loc="left", pad=12)
    simple_axes(ax)
    ax.tick_params(axis="y", length=0)
    save_figure(fig, path)


def permutation_test(shuffles, report, path):
    pairs = report["donor_pairs"]
    # Reconstruct half-credit counts so CSV rounding cannot change equality at the observed score.
    points = np.rint(shuffles["fraction_older_higher"].to_numpy() * pairs * 2).astype(int)
    observed_points = round(report["observed_older_higher_with_half_credit_for_ties"] * 2)
    observed = 100 * observed_points / (2 * pairs)
    values = 100 * points / (2 * pairs)
    at_least_observed = points >= observed_points
    if int(at_least_observed.sum()) != report["shuffle_scores_at_least_observed"]:
        raise ValueError("The histogram tail count does not match the permutation-test summary.")
    # Align equal-width bins to the observed threshold so the tail has its own bins.
    bin_offsets = np.arange(-int(np.ceil(observed / 5)), int(np.ceil((100 - observed) / 5)) + 1)
    bins = observed + 5 * bin_offsets

    fig, ax = plt.subplots(figsize=(8.7, 3.8))
    ax.hist([values[~at_least_observed], values[at_least_observed]], bins=bins, stacked=True,
            color=[BLUE, ORANGE], edgecolor="white", linewidth=0.7)
    ax.axvline(observed, linestyle="--", color=TEXT, linewidth=1.2)
    ax.text(observed + 1.2, 0.96, f"Observed {observed:.1f}%", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=9, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Pairs where the older label scored higher (%)")
    ax.set_ylabel("Shuffles")
    ax.set_title("Within-group age-label permutation test", loc="left", pad=12)
    ax.text(0.99, 0.88, f"One-sided p = {report['one_sided_p_value']:.3f}",
            transform=ax.transAxes, ha="right", va="top", color=ORANGE, fontweight="bold")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e5e8ea", linewidth=0.7)
    simple_axes(ax)
    save_figure(fig, path)


def donor_characteristics(held_out, data_dir):
    geo = read_geo_samples(data_dir / "GSE113957_family.soft.gz")
    cohort = held_out[["geo_accession", "age_years", "actual_older"]].merge(
        geo[["geo_accession", "sex"]], on="geo_accession", how="left", validate="one_to_one"
    )
    cohort["sex"] = cohort["sex"].str.strip().str.casefold()
    if not cohort["sex"].isin(["female", "male"]).all():
        raise ValueError("A selected donor lacks a recognized sex label in GEO.")
    rows = []
    for name, group in [("Younger (20–49)", cohort.loc[cohort["actual_older"].eq(0)]),
                        ("Older (60+)", cohort.loc[cohort["actual_older"].eq(1)]),
                        ("All donors", cohort)]:
        female = int(group["sex"].eq("female").sum())
        male = int(group["sex"].eq("male").sum())
        rows.append({"age_group": name, "donors": len(group), "female_n": female,
                     "female_percent": 100 * female / len(group), "male_n": male,
                     "male_percent": 100 * male / len(group), "min_age": group["age_years"].min(),
                     "median_age": group["age_years"].median(), "max_age": group["age_years"].max()})
    return pd.DataFrame(rows)


def write_tables(held_out, group_labels, data_dir, output_dir):
    characteristics = donor_characteristics(held_out, data_dir)
    group_metrics = pd.DataFrame([
        {"sequencing_group": group, "group_label": group_labels[group], **classification_metrics(frame)}
        for group, frame in held_out.groupby("sequencing_group", sort=True)
    ])
    pooled = pd.DataFrame([{"sequencing_group": "All groups", "group_label": "Pooled",
                            **classification_metrics(held_out)}])
    group_metrics = pd.concat([group_metrics, pooled], ignore_index=True)
    confusion = pd.crosstab(held_out["actual_older"], held_out["called_older"], margins=True)
    confusion = confusion.rename(index={0: "Ages 20–49", 1: "Ages 60+", "All": "Total"},
                                 columns={0: "Predicted 20–49", 1: "Predicted 60+", "All": "Total"})
    confusion.index.name = "Actual age group"
    for name, frame in {"donor_characteristics": characteristics,
                        "held_out_group_metrics": group_metrics,
                        "confusion_matrix": confusion.reset_index()}.items():
        frame.to_csv(output_dir / f"{name}.csv", index=False, lineterminator="\n", float_format="%.12g")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures" / "reproduced")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.output_dir / "held_out_predictions.csv")
    scores = pd.read_csv(args.output_dir / "validation_scores.csv")
    ordering = pd.read_csv(args.output_dir / "within_group_ordering.csv")
    shuffles = pd.read_csv(args.output_dir / "shuffle_scores.csv")
    with (args.output_dir / "analysis_summary.json").open(encoding="utf-8") as source:
        summary = json.load(source)
    held_out = predictions.loc[predictions["design"].eq("Whole sequencing groups held out")]
    groups = sorted(held_out["sequencing_group"].unique())
    group_labels = {group: f"Group {letter}" for group, letter in zip(groups, "ABCD")}

    write_tables(held_out, group_labels, args.data_dir, args.output_dir)
    validation_designs(predictions, held_out, group_labels, args.figures_dir / "validation-designs.png")
    balanced_accuracy(scores, args.figures_dir / "balanced-accuracy.png")
    within_group_ranking(ordering, group_labels, args.figures_dir / "within-group-ranking.png")
    permutation_test(shuffles, summary["within_group_shuffle_test"], args.figures_dir / "permutation-test.png")
    print(f"Generated four figures and three supplementary tables in {args.figures_dir} and {args.output_dir}.")


if __name__ == "__main__":
    main()
