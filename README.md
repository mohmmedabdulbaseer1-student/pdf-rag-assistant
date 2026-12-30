Hybrid PDF RAG Assistant (Text + Scanned OCR)

A Retrieval-Augmented Generation (RAG) document Q&A assistant with a Streamlit web interface that ingests both digital-text PDFs and scanned image PDFs, generates vector embeddings, and answers user questions strictly grounded in the uploaded document with page citations.

How It Works (Architecture)

Show Code
Download diagram SVG

Key Features

• Hybrid Document Ingestion: Extracts selectable text locally via PyMuPDF in milliseconds and automatically falls back to Gemini Vision OCR for scanned image pages.
• Semantic Vector Search: Converts text chunks into embeddings using gemini-embedding-001 and retrieves the most relevant sections via NumPy cosine similarity.
• Anti-Hallucination Guardrails: Enforces strict context-only prompting so the assistant refuses to guess when information is missing from the PDF, returning exact [Pages] citations for every answer.
• Dual Interface: Includes both an interactive CLI (main.py) and a browser-based Streamlit web app (app.py).

Run Locally

bash
git clone https://github.com
cd pdf-rag-assistant
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
# Add GEMINI_API_KEY=your_key to a .env file
streamlit run app.py
Use code with caution.