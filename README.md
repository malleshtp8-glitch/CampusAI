# CampusAI – College FAQ and Student Support Agent

An AI-powered college FAQ assistant with RAG and Human-in-the-Loop workflows.

## Features
- AI-powered FAQ chatbot using Gemini
- TF-IDF and cosine similarity FAQ retrieval
- Human review for sensitive or uncertain queries
- Simulated approval and rejection workflow
- Conversation history
- SQLite database

## Technology Stack
- Python
- Streamlit
- Google Gemini API
- Scikit-learn
- SQLite
- Pandas

## Run locally
1. Install dependencies:
   pip install -r requirements.txt

2. Configure GEMINI_API_KEY as an environment variable.

3. Run:
   streamlit run campusai_app.py

## Security
Never upload API keys, passwords, or private student information.
FAQ records in this prototype are illustrative.
College actions are simulated.

## Deploy on Streamlit Community Cloud
1. Push these files to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `campusai_app.py`.
4. In the app settings, add this secret:

```toml
GEMINI_API_KEY = "your-gemini-api-key"
```

Do not commit the API key or any `.env` / secrets file.
The SQLite database is local to the app runtime; for durable production storage,
connect a managed database.
