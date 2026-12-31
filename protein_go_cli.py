import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import os
import obonet
import Bio
import src
import jax
import flax.linen as nn
import flax.training.train_state as train_state
import sklearn
import optax

from Bio import SeqIO
from config import (
    PROJECT_ROOT,
    DATA_DIR,
    FASTA_DIR,
    MMSEQS2_DIR,
    EMBEDDINGS_DIR,
    FIGURES_DIR,
)
from transformers import AutoTokenizer, EsmModel, logging
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from tqdm.auto import tqdm
from src.models_utils import (
    store_sequence_embeddings,
    load_sequence_embeddings,
    build_dataset,
    ProteinMLP,
    compute_metrics,
    get_go_term_descriptions,
)

from src.protein_go.protein_go_functions import convert_to_tfds, restorable
from flax.training.train_state import TrainState
from src.train import train
from src.plotting import heatmap_plot, training_dynamics_plot, training_overview_plot

logging.set_verbosity_error()

from pipeline import load_model

# Model and tokenizer selection
model_checkpoint = "facebook/esm2_t30_150M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = EsmModel.from_pretrained(model_checkpoint)
model.to("cuda")
print("Tokenizer and model loaded successfully.")

# yes

labels_path = DATA_DIR / "proteins" / "datasets" / "train_terms.tsv.zip"
store_path = DATA_DIR / "proteins" / "datasets" / "go_term_descriptions.csv"

# Load GO term descriptions
go_term_descriptions = get_go_term_descriptions(store_path=store_path)

# Remove generic GO terms
labels = (
    pd.read_csv(labels_path, sep="\t")
    .merge(go_term_descriptions, on="term")
    .query("aspect == 'MFO'")
)
print(f"Value counts for description column:\n{labels['description'].value_counts()}")


# Load FASTA protein sequences
sequence_file = DATA_DIR / "proteins" / "datasets" / "train_sequences.fasta"
fasta_sequences = SeqIO.parse(open(sequence_file), "fasta")

taxonomy_file = DATA_DIR / "proteins" / "datasets" / "train_taxonomy.tsv.zip"
taxonomy = pd.read_csv(taxonomy_file, sep="\t", compression="infer")

data = []
for fasta in fasta_sequences:
    data.append(
        {
            "EntryID": fasta.id,
            "Sequence": str(fasta.seq),
            "Length": len(fasta.seq),
        }
    )


# Merge sequence data with taxonomy and labels, filtering for specific taxonomy IDs (e.g., human, mouse, rat)
sequence_df = (
    pd.DataFrame(data)
    .merge(taxonomy, on="EntryID")
    .merge(labels, on="EntryID")
    .query("taxonomyID in [9606, 10090, 10116]")
)

print(
    f"Dataset contains {sequence_df['EntryID'].nunique()} human, mouse and rat proteins with {sequence_df['term'].nunique()} molecular functions"
)

# Remove generic GO terms and filter for common functions (>=50 occurrences) and sequence length <= 500


print(f"Pre-filtering size: {len(sequence_df)}")

uninteresting_functions = [
    "GO:0003674",  # mol function
    "GO:0005488",  # binding
    "GO:0005515",  # pro binding
]

common_functions = (
    sequence_df["term"].value_counts()[sequence_df["term"].value_counts() >= 50].index
)

sequence_df = sequence_df[~sequence_df["term"].isin(uninteresting_functions)]
sequence_df = sequence_df[sequence_df["term"].isin(common_functions)]
sequence_df = sequence_df[sequence_df["Length"] <= 500]

print(f"Post-filtering size: {len(sequence_df)}")


# Clustering for more representative dataset splitting to prevent overfitting

fasta_df = sequence_df[["EntryID", "Sequence"]].drop_duplicates().set_index("EntryID")

output_fasta = FASTA_DIR / "output.fasta"

print(f"Exporting {len(fasta_df)} sequences to {output_fasta.name}...")
with open(output_fasta, "w") as f:
    for EntryID, row in fasta_df.iterrows():
        f.write(f">{EntryID}\n{row['Sequence']}\n")


os.system(
    f"mmseqs easy-cluster '{output_fasta}' '{MMSEQS2_DIR / 'cluster_res'}' '{MMSEQS2_DIR / 'tmp'}' --min-seq-id 0.4 -c 0.8"
)

print(f"Clustering complete. Results saved in: {MMSEQS2_DIR}")


sequence_df = (
    sequence_df[["EntryID", "Sequence", "Length", "term"]]
    .assign(value=1)
    .pivot(index=["EntryID", "Sequence", "Length"], columns="term", values="value")
    .fillna(0)
    .astype(int)
    .reset_index()
)
# Taking the clustering data
cluster_file = MMSEQS2_DIR / "cluster_res_cluster.tsv"
clusters_df = pd.read_csv(cluster_file, sep="\t", names=["ClusterID", "EntryID"])

# 1 row per protein ID
unique_clusters = clusters_df[["EntryID", "ClusterID"]].drop_duplicates(
    subset="EntryID", keep="first"
)

pre_splitting_df = sequence_df.merge(unique_clusters, on="EntryID", how="left")

# Moving ClusterID to the second column
col = pre_splitting_df.pop("ClusterID")
pre_splitting_df.insert(1, col.name, col)

print(f"Merged cluster and sequence df...")
print(f"Number of unique clusters: {pre_splitting_df['ClusterID'].nunique()}")


# Create a Test set
test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

# Indicies for training, valid and test datasets. Keeping clusters together to prevent data leakage
training_validation_index, test_index = next(
    test_splitter.split(pre_splitting_df, groups=pre_splitting_df["ClusterID"])
)

# Dataframes for (training and validation) and test data sets
df_training_validation = pre_splitting_df.iloc[training_validation_index].reset_index(
    drop=True
)
test_data = pre_splitting_df.iloc[test_index].reset_index(drop=True)

# Trying to balance GO terms across the folds. Imperfect with low GO terms but have to do it.
sgkf = StratifiedGroupKFold(n_splits=5, random_state=42, shuffle=True)

for fold, (train_sequence_ids, valid_sequence_ids) in enumerate(
    sgkf.split(
        df_training_validation,
        df_training_validation["ClusterID"],
        groups=df_training_validation["ClusterID"],
    )
):
    training_data = df_training_validation.iloc[train_sequence_ids]
    validation_data = df_training_validation.iloc[valid_sequence_ids]

# Checking size of the dataset splits
sequence_splits = {"train": training_data, "valid": validation_data, "test": test_data}

for split, df in sequence_splits.items():
    print(f"{split} dataset has {len(df)} entries")


# Extracting and storing mean embedding for each protein sequence
print("Extracting and storing mean embeddings for each protein sequence...")
for split, df in sequence_splits.items():

    if not os.path.exists(
        EMBEDDINGS_DIR
        / f"mean_embeddings_{split}_{model_checkpoint.replace('/', '_')}.feather"
    ):
        print(f"Extracting embeddings for {split} dataset...")
        store_sequence_embeddings(
            sequence_df=df,
            store_prefix=f"mean_embeddings_{split}",
            tokenizer=tokenizer,
            model=model,
            directory=EMBEDDINGS_DIR,
            force=True,
        )

    # Datasets for the model

train_df = load_sequence_embeddings(
    "mean_embeddings_train", model_checkpoint=model_checkpoint, directory=EMBEDDINGS_DIR
)
valid_df = load_sequence_embeddings(
    "mean_embeddings_valid", model_checkpoint=model_checkpoint, directory=EMBEDDINGS_DIR
)
test_df = load_sequence_embeddings(
    "mean_embeddings_test", model_checkpoint=model_checkpoint, directory=EMBEDDINGS_DIR
)

train_ds = convert_to_tfds(train_df, is_training=True)

batch_size = 32
batch = next(iter(train_ds.batch(batch_size)))

emb_shape = batch["embedding"].shape
tar_shape = batch["target"].shape

print(f"Embedding Shape: {emb_shape} (Expected: (32, 640))")

dataset_splits = build_dataset(EMBEDDINGS_DIR, model_checkpoint=model_checkpoint)

targets = list(train_df.columns[train_df.columns.str.contains("GO:")])
mlp = ProteinMLP(num_targets=len(targets))


@jax.jit  # Jax just in time compilation (speeds it all up)
def train_step(state, batch):
    """Run a single training step and update model parametres"""

    def calculate_loss(params):
        """Compute sigmoid cross-entropy loss from logits"""  # (unnormalised numerical scores/sigmoid curve loss)
        logits = state.apply_fn({"params": params}, x=batch["embedding"])
        loss = optax.sigmoid_binary_cross_entropy(logits, batch["target"]).mean()
        return loss

    grad_fn = jax.value_and_grad(calculate_loss, has_aux=False)
    loss, grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss


def eval_step(state, batch) -> dict[str, float]:
    """Run evaluation step. Return mean metrics over the targets"""
    logits = state.apply_fn({"params": state.params}, x=batch["embedding"])
    loss = optax.sigmoid_binary_cross_entropy(logits, batch["target"]).mean()
    target_metrics = calculate_per_target_metrics(logits, batch["target"])
    metrics = {
        "loss": loss.item(),
        **pd.DataFrame(target_metrics).mean(axis=0).to_dict(),
    }
    return metrics


def calculate_per_target_metrics(logits, targets):
    """Compute metrics for each target in a multi-label batch"""
    probs = jax.nn.sigmoid(logits)
    target_metrics = []
    for target, prob in zip(targets, probs):
        target_metrics.append(compute_metrics(target, prob))
    return target_metrics


# 1. Re-initialise the object so it uses the new code
mlp = ProteinMLP(num_targets=len(targets), dim=512)

# 2. Manual Init
variables = mlp.init(jax.random.PRNGKey(0), batch["embedding"], train=False)
params = variables["params"]

# 3. Create State
manual_state = train_state.TrainState.create(
    apply_fn=mlp.apply, params=params, tx=optax.adam(0.001)
)

# 4. Final Training Call
state, metrics = restorable(train)(
    state=manual_state,
    dataset_splits=dataset_splits,
    batch_size=32,
    num_steps=600,
    eval_every=30,
    store_path="proteins/models/mlp_600",
)

training_dynamics_plot(metrics, output_dir=FIGURES_DIR)

valid_probs = []
for valid_batch in dataset_splits["valid"].batch(1).as_numpy_iterator():
    logits = state.apply_fn({"params": state.params}, x=valid_batch["embedding"])
    valid_probs.extend(jax.nn.sigmoid(logits))

valid_true_df = valid_df[["EntryID"] + targets].set_index("EntryID")
valid_prob_df = pd.DataFrame(
    np.stack(valid_probs), columns=targets, index=valid_true_df.index
)

heatmap_plot(valid_true_df, valid_prob_df, output_dir=FIGURES_DIR)

# Quantify

metrics_by_function = {}
for function in targets:
    metrics_by_function[function] = compute_metrics(
        valid_true_df[function].values, valid_prob_df[function].values
    )

# Combining a dictionary of metrics, GO term description dataframe and the number of GO term counts into one dataframe for plotting

metrics_df = pd.DataFrame(metrics_by_function).T
go_term_descriptions_df = go_term_descriptions.set_index("term")
train_counts_df = pd.DataFrame(train_df[targets].sum().to_frame("train_n"))

overview_valid = (
    metrics_df.join(go_term_descriptions_df, how="inner")
    .join(train_counts_df)
    .sort_values("auprc", ascending=False)
)

training_overview_plot(overview_valid, output_dir=FIGURES_DIR)
