import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
import obonet
import Bio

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

logging.set_verbosity_error()

model = "esm2_t33_650M_UR50D"
model_checkpoint = "facebook/esm2_t33_650M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
model = EsmModel.from_pretrained(model_checkpoint)

print("Tokenizer and model loaded successfully.")


def get_go_term_descriptions(store_path: str) -> pd.DataFrame:
    """Get GO term descriptions. Download OBO file if needed. Returns Pandas dataframe"""

    if not os.path.exists(store_path):

        url = "https://current.geneontology.org/ontology/go-basic.obo"
        graph = obonet.read_obo(url)

        id_to_name = {id: data.get("name") for id, data in graph.nodes(data=True)}

        go_term_descriptions = pd.DataFrame(
            zip(id_to_name.keys(), id_to_name.values()),
            columns=["term", "description"],
        )

        go_term_descriptions.to_csv(store_path, index=False)

    else:
        go_term_descriptions = pd.read_csv(store_path)

    return go_term_descriptions


labels_path = DATA_DIR / "proteins" / "datasets" / "train_terms.tsv.zip"
store_path = DATA_DIR / "proteins" / "datasets" / "go_term_descriptions.csv"
go_term_descriptions = get_go_term_descriptions(store_path=store_path)

# Remove generic GO terms e.g "GO:0003674" (molecular function)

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
