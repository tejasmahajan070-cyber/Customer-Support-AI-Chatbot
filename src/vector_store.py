
import pandas as pd
import faiss
import os
import pickle

from sentence_transformers import SentenceTransformer
from preprocessing import load_support_tickets, load_faqs


model = SentenceTransformer("all-MiniLM-L6-v2")


def create_vector_store():

    # Load support tickets
    tickets = load_support_tickets()

    ticket_data = tickets[
        ["Ticket Description", "Resolution"]
    ].copy()

    ticket_data["Source"] = "Support Ticket"

    # Load FAQs
    faqs = load_faqs()

    faq_data = faqs.rename(
        columns={
            "Question": "Ticket Description",
            "Answer": "Resolution"
        }
    ).copy()

    faq_data["Source"] = "FAQ"

    # Combine both datasets
    combined_data = pd.concat(
        [ticket_data, faq_data],
        ignore_index=True
    )

    combined_data = combined_data.fillna("")

    # Prepare searchable text
    texts = (
        combined_data["Ticket Description"]
        + " "
        + combined_data["Resolution"]
    ).tolist()

    # Generate embeddings
    embeddings = model.encode(
        texts,
        show_progress_bar=True
    )

    # Create FAISS index
    index = faiss.IndexFlatL2(
        embeddings.shape[1]
    )

    index.add(embeddings)

    # Save vector database
    os.makedirs("vector_db", exist_ok=True)

    faiss.write_index(
        index,
        "vector_db/support.index"
    )

    with open(
        "vector_db/support_data.pkl",
        "wb"
    ) as f:
        pickle.dump(combined_data, f)

    print("\nVector Store Created Successfully!")
    print("Total Vectors:", index.ntotal)
    print("Support Tickets:", len(ticket_data))
    print("FAQs:", len(faq_data))


if __name__ == "__main__":
    create_vector_store()
