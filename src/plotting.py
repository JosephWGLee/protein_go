import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path

def training_dynamics_plot(metrics: dict, output_dir: Path) -> None:
    """Plot training dynamics and validation metrics over training steps."""
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(9,4))

    #Training loss curve
    learning_data = pd.concat(
        pd.DataFrame(metrics[split]).melt("step").assign(split=split)
        for split in ["train", "valid"]
    )

    sns.lineplot(
        ax=ax[0],
        x="step",
        y="value",
        hue="split",
        data=learning_data[learning_data["variable"] == "loss"],
    )
    ax[0].set_title("Loss over training steps")

    #Validation metrics curve
    sns.lineplot(
        ax=ax[1],
        x="step",
        y="value",
        hue="variable",
        style="variable",
        data=learning_data[learning_data["variable"] != "loss"],
        palette="Set2",
    )
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    ax[1].set_title("Validation metrics over training steps.")

    plt.tight_layout()
    plt.savefig(output_dir / "training_dynamics.png")


def heatmap_plot(valid_true_df: pd.DataFrame, valid_prob_df: pd.DataFrame, output_dir: Path) -> None:
    """Plot heatmaps of true and predicted functional annotations by protein."""
    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(9,4))

    sns.heatmap(
        ax=ax[0],
        data=valid_true_df,
        yticklabels=False,
        xticklabels=False,
        cmap="flare",
    )
    ax[0].set_title("True functional annotations by protein")
    ax[0].set_xlabel("Functional category")

    sns.heatmap(
        ax=ax[1],
        data=valid_prob_df,
        yticklabels=False,
        xticklabels=False,
        cmap="flare"
    )

    ax[1].set_title("Predicted functional annotations by protein")
    ax[1].set_xlabel("Functional category")

    plt.tight_layout()
    plt.savefig(output_dir / "True_predicted_heatmap.png")

#Function to get these all together.

def training_overview_plot(overview_valid: pd.DataFrame, output_dir: Path) -> None:
    """Plot overview of training instances vs validation auPRC."""

    fig = sns.scatterplot(
    x="train_n", y="auprc", data=overview_valid, alpha=0.5, s=50, color="grey"
    )

    fig.set_xlabel("Number of training instances")
    fig.set_ylabel("Validation auPRC")

