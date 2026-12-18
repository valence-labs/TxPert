"""Build a STRING protein-protein interaction graph from the public download.

NOTE: this builds a *newer* graph (STRING v12.0) than the one shipped as
``data/graphs/string/v11.5.parquet``, which is the graph the released
checkpoints were trained on. The output is not a drop-in replacement for it:
write it under a different graph name (e.g. ``graphs/string/v12.0.parquet``,
registered through ``graph.custom_graphs``) rather than overwriting v11.5.

The script stops after mapping protein IDs to gene symbols; writing the edge
list out is left to the caller, who chooses the weight column and the name.
"""

import requests
import pandas as pd
import gzip
import io
from biomart import BiomartServer

# Step 1: Define the URL and the local file path
url = "https://stringdb-downloads.org/download/protein.links.v12.0/9606.protein.links.v12.0.txt.gz"
folder_path = "../data/graph_processing"  # Update to your target folder
file_path = f"{folder_path}/9606.protein.links.v12.0.txt.gz"

# Step 2: Download the file
response = requests.get(url, stream=True)
if response.status_code == 200:
    with open(file_path, "wb") as f:
        f.write(response.content)
    print("Download complete.")
else:
    print(f"Failed to download. Status code: {response.status_code}")


# Step 2.5: Unzip the file
with gzip.open(file_path, "rb") as f_in:
    with open(file_path.replace(".gz", ""), "wb") as f_out:
        f_out.write(f_in.read())
    print("Unzipping complete.")

# Update file_path to the unzipped file
file_path = file_path.replace(".gz", "")
# Step 3: Load the downloaded file into a DataFrame
df = pd.read_csv(file_path, sep=" ")
df = df.replace("9606.", "", regex=True)

# Combine protein1 and protein2 into a single list of unique values
unique_proteins = (
    pd.Series(pd.concat([df["protein1"], df["protein2"]])).unique().tolist()
)


# Step 1: Connect to BioMart
server = BiomartServer("http://www.ensembl.org/biomart")

# Step 2: Select the dataset for human genes
mart = server.datasets["hsapiens_gene_ensembl"]

# Step 3: Retrieve gene symbols and Ensemble IDs
attributes = ["ensembl_peptide_id", "hgnc_symbol"]
G_list = mart.search(
    {
        "filters": {"ensembl_peptide_id": unique_proteins},
        "attributes": ["ensembl_peptide_id", "hgnc_symbol"],
    },
    header=1,
)


# Step 4: Convert the mapping into a DataFrame
gene_mapping_df = pd.read_csv(io.StringIO(G_list.content.decode("utf-8")), sep="\t")


## Map proten IDs to gene symbols
df["protein1"] = df["protein1"].map(
    gene_mapping_df.set_index("Gene stable ID")["Gene name"].to_dict()
)
df["protein2"] = df["protein2"].map(
    gene_mapping_df.set_index("Gene stable ID")["Gene name"].to_dict()
)
