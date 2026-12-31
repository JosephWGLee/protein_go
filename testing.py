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

from pathlib import Path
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

from pipeline import (
    load_model,
    load_labels,
    load_sequences,
    build_sequence_df,
    filter_sequences,
    run_clustering,
    add_clusters,
    split_data,
    get_embedding_df,
)

model_checkpoint = "facebook/esm2_t30_150M_UR50D"

tokenizer, model = load_model(model_checkpoint)

labels_df, go_term_descriptions = load_labels(DATA_DIR)

fasta_df, taxonomy_df = load_sequences(DATA_DIR)

sequence_df = build_sequence_df(fasta_df, taxonomy_df, labels_df)

filtered_df = filter_sequences(sequence_df)

cluster_df = run_clustering(sequence_df, FASTA_DIR, MMSEQS2_DIR)

pre_splitting_df = add_clusters(cluster_df, filtered_df)

sequence_splits = split_data(pre_splitting_df)

embedding_dataframes = get_embedding_df(
    sequence_splits, EMBEDDINGS_DIR, tokenizer, model, model_checkpoint
)
