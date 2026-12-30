import os
import json
import pymupdf
import numpy as np
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

class PDFRagEngine:
    def __init__(self, store_path: str = "vector_store.json"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY missing in .env file!")
        self.client = genai.Client(api_key=api_key)
        self.store_path = store_path
        self.chunks = []
        # Automatic fallback chain if one model has a 503 traffic spike
                # Use gemini-3.5-flash-lite first (fast, uncrowded, active for your key)
        self.models = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.8-pro"]

    def _generate_with_fallback(self, contents):
        last_error = None
        for model_name in self.models:
            try:
                return self.client.models.generate_content(
                    model=model_name,
                    contents=contents
                )
            except Exception as e:
                print(f"  [!] {model_name} busy ({e}), switching to backup model...")
                last_error = e
        raise last_error

    def _chunk_text(self, text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            start += (chunk_size - overlap)
        return chunks

    def _get_embedding(self, text: str) -> list[float]:
        result = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=text
        )
        return result.embeddings[0].values

    def _ocr_scanned_page(self, page) -> str:
        """Converts a scanned PDF page to PNG bytes and extracts text using Gemini Vision."""
        pix = page.get_pixmap(dpi=85)
        img_bytes = pix.tobytes("png")
        response = self._generate_with_fallback([
            types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
            "Extract all readable text from this scanned document page accurately. Return only the extracted text."
        ])
        return response.text or ""

    def ingest_pdf(self, pdf_path: str) -> int:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        print(f"[1/3] Reading {pdf_path}...")
        doc = pymupdf.open(pdf_path)
        records = []

        max_ocr_pages = 3
        ocr_count = 0

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text().strip()
            
            if not text:
                if ocr_count >= max_ocr_pages:
                    print(f"  -> Reached {max_ocr_pages}-page OCR limit for scanned pages. Stopping scan.")
                    break
                print(f"  -> Page {page_num} is a scanned image. Running Gemini Vision OCR...")
                text = self._ocr_scanned_page(page)
                ocr_count += 1

            for chunk in self._chunk_text(text):
                records.append({"page": page_num, "text": chunk})

        if not records:
            raise ValueError("Could not extract any readable text from this PDF.")

        print(f"[2/3] Generating vector embeddings for {len(records)} chunks...")
        for rec in records:
            rec["embedding"] = self._get_embedding(rec["text"])

        with open(self.store_path, "w", encoding="utf-8") as f:
            json.dump(records, f)

        self.chunks = records
        print(f"[3/3] Saved vector index to {self.store_path}!")
        return len(records)

    def load_store(self) -> bool:
        if os.path.exists(self.store_path):
            with open(self.store_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            return True
        return False

    def ask(self, question: str, top_k: int = 3) -> dict:
        if not self.chunks and not self.load_store():
            raise RuntimeError("No indexed PDF found. Run ingest_pdf() first.")

        q_vec = np.array(self._get_embedding(question))
        scored = []

        for item in self.chunks:
            doc_vec = np.array(item["embedding"])
            similarity = np.dot(q_vec, doc_vec) / (np.linalg.norm(q_vec) * np.linalg.norm(doc_vec))
            scored.append((similarity, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_matches = [item for _, item in scored[:top_k]]

        context = "\n\n---\n\n".join([f"[Page {m['page']}]: {m['text']}" for m in top_matches])
        pages = sorted(list({m["page"] for m in top_matches}))

        prompt = f"""Answer the question using ONLY the context below. If the answer is not in the context, say "I cannot find that in the uploaded PDF."

CONTEXT:
{context}

QUESTION:
{question}"""

        response = self._generate_with_fallback(prompt)
        return {"answer": response.text, "pages": pages}
