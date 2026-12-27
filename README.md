# Customer Support AI Chatbot | RAG-Based System

An AI-powered customer support chatbot built using Retrieval-Augmented Generation (RAG). The system retrieves relevant information from support tickets and FAQ datasets, then uses Google Gemini to generate context-aware responses.

## Project Overview

This project demonstrates how AI and semantic search can be combined to build a customer support assistant that can answer knowledge-based questions, maintain conversation context, and recommend human support when reliable information is unavailable.

## Features

- Retrieval-Augmented Generation (RAG)
- Semantic search using FAISS
- Sentence Transformer embeddings
- Google Gemini AI integration
- FAQ-based question answering
- Customer support ticket retrieval
- Conversation history and contextual follow-ups
- Human support escalation for unresolved queries
- AI-generated support ticket summaries
- Interactive Streamlit web interface

## Tech Stack

- Python
- Pandas
- NumPy
- Sentence Transformers
- FAISS
- Google Gemini API
- Streamlit
- Python-dotenv

## How It Works

1. Support ticket and FAQ datasets are loaded and cleaned.
2. Sentence Transformers convert support information into vector embeddings.
3. FAISS stores and searches the vector representations.
4. Relevant context is retrieved for a user's query.
5. Google Gemini generates a response based on the retrieved information.
6. If reliable context is unavailable, the chatbot recommends human support.
7. The system also supports AI-generated support ticket summaries.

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
│   ├── support.index
│   └── support_data.pkl
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/tejasmahajan070-cyber/Customer-Support-AI-Chatbot.git
cd Customer-Support-AI-Chatbot
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Gemini API

Create a `.env` file in the project root directory:

```text
GEMINI_API_KEY=your_api_key_here
```

Replace `your_api_key_here` with your own Gemini API key.

**Never upload your API key or `.env` file to GitHub.**

### 4. Run the Application

```bash
streamlit run app.py
```

## Datasets

The project uses:

- Customer Support Ticket Dataset
- FAQ Question-Answer Dataset

The quality of generated responses depends on the quality and relevance of the retrieved data. The chatbot recommends human support when the available context is insufficient or unreliable.

## Future Improvements

- Improve retrieval relevance and ranking
- Integrate verified product documentation
- Add real customer support ticket management
- Improve response evaluation and testing
- Expand the knowledge base with reliable support FAQs

## Author

**Tejas Mahajan**

GitHub: [tejasmahajan070-cyber](https://github.com/tejasmahajan070-cyber)

## Disclaimer

This project is developed for learning and demonstration purposes. AI-generated responses should be verified, and unresolved or product-specific issues may require assistance from a human support agent.
