import pandas as pd
import os
import re


def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_support_tickets():
    path = "data/support_tickets/customer_support_tickets.csv"
    df = pd.read_csv(path)

    df["Ticket Description"] = df["Ticket Description"].apply(clean_text)
    df["Resolution"] = df["Resolution"].apply(clean_text)

    df = df.dropna(subset=["Ticket Description", "Resolution"])

    return df


if __name__ == "__main__":
    df = load_support_tickets()

    print("Cleaned Dataset Shape:", df.shape)
    print("\nSample Cleaned Tickets:")
    print(df[["Ticket Description", "Resolution"]].head(5))