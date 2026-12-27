
# Customer Support AI Chatbot (RAG-Based System)

## Project Overview
An AI-powered customer support chatbot that uses Retrieval-Augmented Generation (RAG) to answer customer queries using support ticket data and conversation context.

## Features
- AI-powered customer support chatbot
- Retrieval-Augmented Generation (RAG)
- FAISS vector search
- Sentence Transformer embeddings
- Gemini AI integration
- Conversation history and context memory
- Customer issue escalation to human support
- AI-generated support ticket summaries
- Interactive Streamlit web interface

## Technologies Used
- Python
- Pandas
- NumPy
- Sentence Transformers
- FAISS
- Google Gemini API
- Streamlit
- Python-dotenv

## Project Structure
```text
Customer_Support_AI_Chatbot/
├── data/
│   ├── faqs/
│   └── support_tickets/
├── src/
│   ├── preprocessing.py
│   ├── vector_store.py
│   └── chatbot.py
├── vector_db/
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

## Installation

1. Clone this repository.

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your Gemini API key:

```text
GEMINI_API_KEY=your_api_key_here
```

4. Run the chatbot web application:

```bash
streamlit run app.py
```

## How It Works
1. Customer support ticket data is cleaned and preprocessed.
2. Sentence Transformer converts support text into embeddings.
3. FAISS retrieves relevant support cases for customer queries.
4. Gemini generates responses based on retrieved context.
5. Conversation history supports follow-up questions.
6. Complex or unresolved queries trigger human support escalation.
7. The system generates AI-based support ticket summaries.

## Datasets
- Customer Support Ticket Dataset
- Customer Support Conversations on Twitter
- Question-Answer Dataset (FAQ Style)

## Future Scope
- Improved retrieval relevance
- Better FAQ integration
- Support ticket management integration
- Deployment as a cloud-based chatbot

## Author
Customer Support AI Chatbot Project
