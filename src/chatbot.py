
import faiss
import pickle
import os

from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = SentenceTransformer("all-MiniLM-L6-v2")

index = faiss.read_index(
    "vector_db/support.index"
)

with open(
    "vector_db/support_data.pkl",
    "rb"
) as f:
    support_data = pickle.load(f)


# Retrieve relevant FAQ and support ticket context
def retrieve_context(query, top_k=4):

    query_embedding = model.encode([query])

    distances, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for distance, idx in zip(
        distances[0],
        indices[0]
    ):

        if idx < 0 or idx >= len(support_data):
            continue

        row = support_data.iloc[idx]

        results.append(
            f"Source: {row['Source']}\n"
            f"Relevance Distance: {distance:.2f}\n"
            f"Customer Question or Issue: "
            f"{row['Ticket Description']}\n"
            f"Answer or Resolution: "
            f"{row['Resolution']}"
        )

    return "\n\n".join(results)


# Generate chatbot response
def chatbot_response(query, chat_history=None):

    context = retrieve_context(query)

    if chat_history is None:
        chat_history = []

    conversation = ""

    for message in chat_history[-6:]:

        conversation += (
            f"{message['role']}: "
            f"{message['content']}\n"
        )

    prompt = f"""
You are a helpful and professional Customer Support AI Assistant.

Your job is to help customers using the retrieved FAQ answers
and historical support ticket information.

IMPORTANT RULES:

1. Understand the customer's actual question before answering.

2. Use retrieved information only when it is relevant
   to the customer's current problem.

3. FAQ records may contain general knowledge.
   Support ticket records may contain customer problems
   and their resolutions.

4. Do not treat unrelated FAQ answers or unrelated
   historical tickets as solutions to the customer's issue.

5. If a relevant FAQ directly answers the question,
   explain the answer clearly and naturally.

6. If a relevant support ticket contains a resolution,
   explain the useful troubleshooting steps in simple language.

7. Never invent company policies, product instructions,
   refund rules, contact details, or technical solutions.

8. If the retrieved context is irrelevant or insufficient,
   honestly explain that the available knowledge does not
   contain a reliable answer.

9. Ask a useful clarification question if the customer's
   issue is unclear and more information may help.

10. Recommend human support when the problem is complex,
    unresolved, or cannot be safely answered from context.

11. Maintain conversation context and avoid repeating
    the same generic answer unnecessarily.

12. Be polite, clear, concise, and helpful.

ESCALATION INSTRUCTION:

If the issue genuinely requires human support,
include the exact marker [ESCALATE] at the end of your response.

Do not include this marker for normal FAQ answers,
useful troubleshooting advice, or clarification questions.

Retrieved Support Context:
{context}

Previous Conversation:
{conversation}

Current Customer Question:
{query}

Provide the best helpful answer.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    answer = response.text.strip()

    needs_escalation = "[ESCALATE]" in answer

    answer = answer.replace(
        "[ESCALATE]",
        ""
    ).strip()

    if needs_escalation:
        answer += """

This issue may require assistance from a human support agent.
"""

    return answer, needs_escalation


# Generate AI support ticket summary
def generate_ticket_summary(customer_issue):

    prompt = f"""
You are a customer support ticket summarization assistant.

Create a concise support ticket summary.

Include:
1. Issue Summary
2. Product or Service
3. Problem Description
4. Customer Impact
5. Priority (Low, Medium, High)

Do not invent missing details.
If information is unavailable, write "Not specified".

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

            customer_issue = input(
                "Enter customer complaint: "
            )

            summary = generate_ticket_summary(
                customer_issue
            )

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
            print(
                "\n[!] Escalation required: "
                "Human support recommended."
            )

        print()
