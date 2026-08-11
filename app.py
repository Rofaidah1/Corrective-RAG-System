import os
import pickle
import numpy as np
import faiss
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import re

st.set_page_config(page_title="Corrective RAG System", layout="wide")
st.title(" Corrective RAG System")
st.write("Ask a question about the provided documents. The system evaluates retrieval quality and corrects weak retrieval.")

BASE_DIR = r"C:\Users\DELL\Downloads\PROJECTS\corrective_rag_improved"
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
INDEX_PATH = os.path.join(ARTIFACTS_DIR, "rag_index.faiss")
CHUNKS_PATH = os.path.join(ARTIFACTS_DIR, "chunks.pkl")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GENERATOR_MODEL = "google/flan-t5-small"
RETRIEVAL_THRESHOLD = 0.32
CHUNK_THRESHOLD = 0.28

@st.cache_resource
def load_system():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GENERATOR_MODEL).to("cpu")
    model.eval()
    return index, chunks, embedder, tokenizer, model

if not os.path.exists(INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
    st.error("Artifacts are missing. Run the final cells in corrective_rag_model.ipynb first.")
    st.stop()

def retrieve(query, index, chunks, embedder, k=5):

    query_embedding = embedder.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    
    scores, ids = index.search(query_embedding, k)

    results = []

   
    query_words = set(
        re.findall(r"\b[a-zA-Z0-9]+\b", query.lower())
    )

    for score, idx in zip(scores[0], ids[0]):

        if idx == -1:
            continue

        item = dict(chunks[idx])

        text_lower = item["text"].lower()

        
        keyword_matches = sum(
            1 for word in query_words
            if len(word) > 2 and word in text_lower
        )

        
        boosted_score = float(score) + (
            0.20 * keyword_matches
        )

        item["score"] = boosted_score

        results.append(item)

    
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:k]
def evaluate_context(results):
    if not results:
        return False, 0.0
    scores = sorted([r["score"] for r in results], reverse=True)
    top_score = scores[0]
    quality = float(np.mean(scores[:2]))
    good = top_score >= RETRIEVAL_THRESHOLD or quality >= RETRIEVAL_THRESHOLD
    return good, quality

def filter_relevant_chunks(results):
    return [r for r in results if r["score"] >= CHUNK_THRESHOLD]

def rewrite_query(query):
    q = query.strip()
    lower = q.lower()
    if lower.startswith("what is "):
        return f"{q[8:].strip()} definition explanation"
    if lower.startswith("what are "):
        return f"{q[9:].strip()} definition explanation"
    if lower.startswith("how does "):
        return f"{q[9:].strip()} how works explanation"
    if lower.startswith("how do "):
        return f"{q[7:].strip()} how works explanation"
    if lower.startswith("why is "):
        return f"{q[7:].strip()} reason explanation"
    if lower.startswith("why are "):
        return f"{q[8:].strip()} reason explanation"
    return f"{q} detailed explanation"

def build_context(results):
    return "\n\n".join(f"Source: {r['source']}\n{r['text']}" for r in results)

def generate_answer(query, results, tokenizer, model):
    if not results:
        return "I couldn't find enough information in the provided documents."
    prompt = f"""Answer the question using ONLY the context below.

If the context does not contain enough information, say:
I couldn't find enough information in the provided documents.

Do not use outside knowledge.

Question:
{query}

Context:
{build_context(results)}

Answer:
"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {key: value.to("cpu") for key, value in inputs.items()}
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=180, do_sample=False)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
    return answer or "I couldn't find enough information in the provided documents."

def corrective_rag(query, index, chunks, embedder, tokenizer, model, k=5):
    initial_results = retrieve(query, index, chunks, embedder, k)
    initial_ok, initial_score = evaluate_context(initial_results)
    corrected = False
    rewritten_query = query
    final_results = initial_results
    final_score = initial_score

    if not initial_ok:
        corrected = True
        rewritten_query = rewrite_query(query)
        final_results = retrieve(rewritten_query, index, chunks, embedder, k)
        final_ok, final_score = evaluate_context(final_results)
        if not final_ok:
            return {
                "answer": "I couldn't find enough information in the provided documents.",
                "initial_score": initial_score,
                "final_score": final_score,
                "corrected": True,
                "rewritten_query": rewritten_query,
                "results": filter_relevant_chunks(final_results),
            }

    filtered_results = filter_relevant_chunks(final_results)
    if not filtered_results:
        return {
            "answer": "I couldn't find enough information in the provided documents.",
            "initial_score": initial_score,
            "final_score": final_score,
            "corrected": corrected,
            "rewritten_query": rewritten_query,
            "results": [],
        }

    return {
        "answer": generate_answer(query, filtered_results, tokenizer, model),
        "initial_score": initial_score,
        "final_score": final_score,
        "corrected": corrected,
        "rewritten_query": rewritten_query,
        "results": filtered_results,
    }

question = st.text_input("Ask your question:", placeholder="Example: What is Retrieval-Augmented Generation?")

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Loading models and running Corrective RAG..."):
            index, chunks, embedder, tokenizer, model = load_system()
            result = corrective_rag(question, index, chunks, embedder, tokenizer, model)

        st.subheader(" Answer")
        st.write(result["answer"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Initial Score", f"{result['initial_score']:.3f}")
        c2.metric("Final Score", f"{result['final_score']:.3f}")
        c3.metric("Correction Used", "Yes" if result["corrected"] else "No")

        if result["corrected"]:
            st.info("Rewritten Query: " + result["rewritten_query"])

        st.subheader(" Sources")
        shown_sources = set()
        for item in result["results"]:
            source = item["source"]
            if source in shown_sources:
                continue
            shown_sources.add(source)
            with st.expander(f"📄 {source} — Score: {item['score']:.3f}"):
                st.write(item["text"])