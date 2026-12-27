import pandas as pd
import faiss
import os
import pickle
from sentence_transformers import SentenceTransformer

from preprocessing import load_support_tickets

model = SentenceTransformer("all-MiniLM-L6-v2")


def create_vector_store():
    df = load_support_tickets()

    texts = (
        df["Ticket Description"] + " " + df["Resolution"]
    ).tolist()

    embeddings = model.encode(texts, show_progress_bar=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs("vector_db", exist_ok=True)

    faiss.write_index(index, "vector_db/support.index")

    with open("vector_db/support_data.pkl", "wb") as f:
        pickle.dump(df, f)

    print("Vector Store Created Successfully!")
    print("Total Vectors:", index.ntotal)


if __name__ == "__main__":
    create_vector_store()