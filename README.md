# AskIt – RAG-Based College Enquiry Chatbot

AskIt is an AI-powered chatbot that uses Retrieval-Augmented Generation (RAG) to answer student queries using college documents from Symbiosis Institute of Technology, Pune.

## Features

- PDF document ingestion and text chunking.
- Semantic search using Gemini embeddings.
- Persistent vector storage using ChromaDB.
- Context-aware answer generation using Gemini LLM.
- Source citations with document names and page numbers.
- Relevance filtering to reduce hallucinations.
- Interactive Streamlit interface with chat history.
- Handling of unsupported and out-of-domain queries.

## Technology Stack

- Python
- Google Gemini API
- ChromaDB
- Streamlit
- PyPDF
- NumPy
- Git and GitHub

## Architecture

PDF Documents → Text Extraction → Chunking → Embeddings → ChromaDB → Semantic Retrieval → Context Filtering → Gemini LLM → Answer with Citations

## Screenshots

### Chatbot Response

![Chatbot Response](screenshots/chatbot_response.png.png)

### Source Citations

![Source Citations](screenshots/source_citations.png.png)

### Unsupported Query Handling

![Unknown Query](screenshots/unknown_query.png.png)

## Evaluation

The chatbot was manually evaluated using 10 questions covering factual retrieval, semantic search, institutional policies and out-of-domain queries.

| Metric | Result |
|---|---|
| Total questions | 10 |
| Correct responses | UPDATE |
| Partially correct responses | UPDATE |
| Incorrect responses | UPDATE |
| Manual evaluation score | UPDATE% |

## Local Setup

Clone the repository:

```bash
git clone https://github.com/Shloka-Patel/rag-chatbot.git
cd rag-chatbot
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure GEMINI_API_KEY in `.streamlit/secrets.toml`.

Run the application:

```bash
streamlit run app.py
```

## Limitations

- Answer quality depends on the indexed documents.
- Gemini API rate limits may affect availability.
- Information not present in the knowledge base may not be answered.

## Future Enhancements

- Hybrid semantic and keyword search.
- Automated RAG evaluation.
- Multilingual support.
- Multi-turn contextual retrieval.

## Live Demo

Deployment link coming soon.

## Disclaimer

This project is developed for educational purposes and is not an official SIT enquiry platform.
