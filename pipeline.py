import torch
import pandas as pd
import Bio
import subprocess
import sklearn
import os

from Bio import SeqIO
from transformers import AutoTokenizer, EsmModel, PreTrainedModel, PreTrainedTokenizer
from src.models_utils import get_go_term_descriptions
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.models_utils import (
    store_sequence_embeddings,
    load_sequence_embeddings,
    build_dataset,
    ProteinMLP,
    compute_metrics,
    get_go_term_descriptions,
)


def load_model(model_checkpoint: str) -> tuple[PreTrainedTokenizer, PreTrainedModel]:
    """Load an ESM2 tokeniser and model, use the GPU if possible"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = EsmModel.from_pretrained(model_checkpoint)
    print(f"Loaded {model_checkpoint} on {device}.")
    return tokenizer, model


def load_labels(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Labels and keeps molecular function terms"""
    labels_path = data_dir / "proteins" / "datasets" / "train_terms.tsv.zip"
    store_path = data_dir / "proteins" / "datasets" / "go_term_descriptions.csv"
    go_term_descriptions = get_go_term_descriptions(store_path=store_path)
    labels_df = (
        pd.read_csv(labels_path, sep="\t")
        .merge(go_term_descriptions, on="term")
        .query("aspect == 'MFO'")
    )
    print(
        f"Value counts for description column:\n{labels_df['description'].value_counts()}"
    )
    return labels_df, go_term_descriptions


def load_sequences(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads protein sequences and taxonomy tables"""
    sequence_file = data_dir / "proteins" / "datasets" / "train_sequences.fasta"
    fasta_data = []
    with open(sequence_file) as handle:
        for fasta in SeqIO.parse(handle, "fasta"):
            fasta_data.append(
                {
                    "EntryID": fasta.id,
                    "Sequence": str(fasta.seq),
                    "Length": len(fasta.seq),
                }
            )
    fasta_df = pd.DataFrame(fasta_data)
    taxonomy_file = data_dir / "proteins" / "datasets" / "train_taxonomy.tsv.zip"
    taxonomy_df = pd.read_csv(taxonomy_file, sep="\t")
    print("FASTA and taxonomy dataframes created")
    return fasta_df, taxonomy_df


def build_sequence_df(fasta, taxonomy, labels) -> pd.DataFrame:
    """Merges taxonomy, labels and sequence dataframe to create sequence dataframe"""
    sequence_df = (
        fasta.merge(taxonomy, on="EntryID")
        .merge(labels, on="EntryID")
        .query("taxonomyID in [9606, 10090, 10116]")
    )
    print("FASTA, taxonomy and labels dataframes merged to create sequence dataframe")
    return sequence_df


def filter_sequences(
    sequences: pd.DataFrame, min_count: int = 50, max_length: int = 500
) -> pd.DataFrame:
    """Filters out rare, uninteresting functions and filters sequences by length"""
    print(f"Pre-filtering size: {len(sequences)}")
    uninteresting_functions = [
        "GO:0003674",  # mol function
        "GO:0005488",  # binding
        "GO:0005515",  # pro binding
    ]
    common_functions = (
        sequences["term"]
        .value_counts()[sequences["term"].value_counts() >= min_count]
        .index
    )
    filtered_df = sequences[
        (~sequences["term"].isin(uninteresting_functions))
        & (sequences["term"].isin(common_functions))
        & (sequences["Length"] <= max_length)
    ]
    print(f"Post-filtering size: {len(sequences)}")
    print(f"Filtered dataframe created")
    return filtered_df


def run_clustering(
    filtered: pd.DataFrame,
    fasta_output_dir: Path,
    mmseqs2_output_dir: Path,
    min_seq_id: float = 0.4,
    coverage: float = 0.8,
) -> tuple[pd.DataFrame]:
    """Run MMSeqs2 to cluster FASTA files. Return the clusters as a dataframe"""
    mmseqs2_output_dir.mkdir(parents=True, exist_ok=True)
    fasta_output_dir.mkdir(parents=True, exist_ok=True)
    filtered_df = (
        filtered[["EntryID", "Sequence"]].drop_duplicates().set_index("EntryID")
    )
    output_fasta = fasta_output_dir / "output.fasta"
    print(f"Exporting {len(filtered_df)} sequences to {output_fasta.name}...")
    with open(output_fasta, "w") as f:
        for EntryID, row in filtered_df.iterrows():
            f.write(f">{EntryID}\n{row['Sequence']}\n")
    subprocess.run(
        [
            "mmseqs",
            "easy-cluster",
            str(output_fasta),
            str(mmseqs2_output_dir / "cluster_res"),
            str(mmseqs2_output_dir / "tmp"),
            "--min-seq-id",
            str(min_seq_id),
            "-c",
            str(coverage),
        ],
        check=True,
    )
    print(f"Clustering complete. Results saved in: {mmseqs2_output_dir}")

    cluster_file = mmseqs2_output_dir / "cluster_res_cluster.tsv"
    clusters_df = pd.read_csv(cluster_file, sep="\t", names=["ClusterID", "EntryID"])
    unique_clusters = clusters_df[["EntryID", "ClusterID"]].drop_duplicates(
        subset="EntryID", keep="first"
    )
    return unique_clusters


def add_clusters(clusters: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    """Add Cluster IDs to filtered column"""
    sequence_df = (
        filtered[["EntryID", "Sequence", "Length", "term"]]
        .assign(value=1)
        .pivot(index=["EntryID", "Sequence", "Length"], columns="term", values="value")
        .fillna(0)
        .astype(int)
        .reset_index()
    )

    # clusters_df = pd.read_csv(clusters, sep="\t", names=["ClusterID", "EntryID"])
    # unique_clusters = clusters_df[["EntryID", "ClusterID"]].drop_duplicates(subset="EntryID", keep="first")
    pre_splitting_df = sequence_df.merge(clusters, on="EntryID", how="left")

    col = pre_splitting_df.pop("ClusterID")
    pre_splitting_df.insert(1, col.name, col)

    print(f"Merged cluster and sequence df...")
    print(f"Number of unique clusters: {pre_splitting_df['ClusterID'].nunique()}")

    return pre_splitting_df


def split_data(
    pre_splitting: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    n_folds: int = 5,
) -> dict[str, pd.DataFrame]:
    """Create a dictionary of train/test/validation splits"""
    test_splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    training_validation_index, test_index = next(
        test_splitter.split(pre_splitting, groups=pre_splitting["ClusterID"])
    )
    df_training_validation = pre_splitting.iloc[training_validation_index].reset_index(
        drop=True
    )
    test_data = pre_splitting.iloc[test_index].reset_index(drop=True)

    sgkf = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=random_state
    )

    # retain last fold only
    for _, (train_sequence_ids, valid_sequence_ids) in enumerate(
        sgkf.split(
            df_training_validation,
            df_training_validation["ClusterID"],
            groups=df_training_validation["ClusterID"],
        )
    ):

        training_data = df_training_validation.iloc[train_sequence_ids]
        validation_data = df_training_validation.iloc[valid_sequence_ids]

    sequence_splits = {
        "train": training_data,
        "valid": validation_data,
        "test": test_data,
    }

    for split, df in sequence_splits.items():
        print(f"{split} dataset has {len(df)} entries")

    return sequence_splits


def get_embedding_df(
    sequence_splits: dict,
    embeddings_dir: Path,
    tokenizer: PreTrainedTokenizer,
    model: PreTrainedModel,
    model_checkpoint: str,
) -> dict:
    """Create embeddings for each data split"""

    print("Extracting and storing mean embeddings for each protein sequence...")

    for split, df in sequence_splits.items():
        if not os.path.exists(
            embeddings_dir
            / f"mean_embeddings_{split}_{model_checkpoint.replace('/', '_')}.feather"
        ):
            store_sequence_embeddings(
                sequence_df=df,
                store_prefix=f"mean_embeddings_{split}",
                tokenizer=tokenizer,
                model=model,
                directory=embeddings_dir,
                force=True,
            )

    ttv_dic = {}

    for string in [
        "mean_embeddings_train",
        "mean_embeddings_valid",
        "mean_embeddings_test",
    ]:
        ttv_dic[string] = load_sequence_embeddings(
            string, model_checkpoint=model_checkpoint, directory=embeddings_dir
        )

    print("beans")
    return ttv_dic
