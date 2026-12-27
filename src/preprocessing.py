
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

    # Remove missing or empty descriptions and resolutions
    df = df[
        (df["Ticket Description"] != "") &
        (df["Resolution"] != "")
    ]

    return df


def load_faqs():
    faq_files = [
        "data/faqs/S08_question_answer_pairs.txt",
        "data/faqs/S09_question_answer_pairs.txt",
        "data/faqs/S10_question_answer_pairs.txt"
    ]

    faq_data = []

    for file_path in faq_files:
        if not os.path.exists(file_path):
            print(f"FAQ file not found: {file_path}")
            continue

        df = pd.read_csv(
            file_path,
            sep="\t",
            encoding="latin-1",
            on_bad_lines="skip"
        )

        df.columns = df.columns.str.strip()

        if "Question" in df.columns and "Answer" in df.columns:
            df = df[["Question", "Answer"]].copy()

            df["Question"] = df["Question"].apply(clean_text)
            df["Answer"] = df["Answer"].apply(clean_text)

            df = df.dropna(subset=["Question", "Answer"])

            faq_data.append(df)

    if faq_data:
        combined_faqs = pd.concat(faq_data, ignore_index=True)
        combined_faqs = combined_faqs.drop_duplicates()

        return combined_faqs

    return pd.DataFrame(columns=["Question", "Answer"])


if __name__ == "__main__":
    tickets = load_support_tickets()
    faqs = load_faqs()

    print("Support Tickets Shape:", tickets.shape)
    print("FAQs Shape:", faqs.shape)

    print("\nSample FAQs:")
    print(faqs.head())
