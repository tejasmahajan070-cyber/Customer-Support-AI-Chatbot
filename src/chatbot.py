
import faiss
import pickle
import os

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index("vector_db/support.index")

with open("vector_db/support_data.pkl", "rb") as f:
    support_data = pickle.load(f)


# Retrieve relevant support context
def retrieve_context(query, top_k=3):
    query_embedding = model.encode([query])

    distances, indices = index.search(query_embedding, top_k)

    results = []

    for idx in indices[0]:
        if idx < len(support_data):
            row = support_data.iloc[idx]

            results.append(
                f"Customer Issue: {row['Ticket Description']}\n"
                f"Resolution: {row['Resolution']}"
            )

    return "\n\n".join(results)


# Generate chatbot response with conversation memory
def chatbot_response(query, chat_history=None):
    context = retrieve_context(query)

    if chat_history is None:
        chat_history = []

    conversation = ""

    for message in chat_history:
        conversation += (
            f"{message['role']}: {message['content']}\n"
        )

    prompt = f"""
You are a helpful customer support AI assistant.

Instructions:
1. Answer using the support context and conversation history.
2. Do not invent solutions, phone numbers, email addresses,
   policies, or contact details.
3. If the context does not contain a reliable answer,
   clearly say that the available information is insufficient.
4. For unresolved or complex problems, recommend human support.
5. Be polite, clear, and helpful.

Support Context:
{context}

Previous Conversation:
{conversation}

Current Customer Question:
{query}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text

    escalation_keywords = [
        "insufficient information",
        "not enough information",
        "contact support",
        "human support",
        "unable to resolve",
        "cannot resolve",
        "not able to resolve"
    ]

    needs_escalation = any(
        keyword in answer.lower()
        for keyword in escalation_keywords
    )

    if needs_escalation:
        answer += """

ESCALATION ALERT

This issue may require assistance from a human support agent.
Please contact the support team for further assistance.
"""

    return answer, needs_escalation


# Generate AI support ticket summary
def generate_ticket_summary(customer_issue):
    prompt = f"""
You are a customer support ticket summarization assistant.

Create a concise support ticket summary from the customer complaint.

Include:
1. Issue Summary
2. Product or Service
3. Problem Description
4. Customer Impact
5. Priority (Low, Medium, High)

Do not invent missing details.
If any information is unavailable, write "Not specified".

Customer Complaint:
{customer_issue}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# Main chatbot application
if __name__ == "__main__":
    chat_history = []

    print("Customer Support AI Chatbot")
    print("Type 'summary' to generate a support ticket summary.")
    print("Type 'reset' to clear conversation.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ")

        if question.lower() == "exit":
            break

        if question.lower() == "reset":
            chat_history = []
            print("Conversation reset!\n")
            continue

        if question.lower() == "summary":
            customer_issue = input("Enter customer complaint: ")

            summary = generate_ticket_summary(customer_issue)

            print("\nSupport Ticket Summary:\n")
            print(summary)
            print()

            continue

        answer, escalation = chatbot_response(
            question,
            chat_history
        )

        chat_history.append({
            "role": "user",
            "content": question
        })

        chat_history.append({
            "role": "assistant",
            "content": answer
        })

        print("\nChatbot:", answer)

        if escalation:
            print("\n[!] Escalation required: Human support recommended.")

        print()
