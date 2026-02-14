"""
Hybrid RAG Flask App (CPU-Only, Local Artifacts)
Author: MLOps Engineer
"""

import os
import time
import logging
from datetime import datetime
from collections import defaultdict
import numpy as np
import faiss
import pickle
import pandas as pd
import json

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from transformers import pipeline
from nltk.tokenize import word_tokenize
import nltk

nltk.download("punkt", quiet=True)

# ============================================================================
# FLASK INIT
# ============================================================================
app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# LOCAL ARTIFACTS PATH
# ============================================================================
ARTIFACTS_DIR = os.path.join(os.getcwd(), "rag_artifacts_bundle")
logger.info(f"Using local artifacts from: {ARTIFACTS_DIR}")

# ============================================================================
# CONFIG (HARDCODED SINCE NO config.json)
# ============================================================================
config = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",  # pretrained for local embedding
    "generator_model": "google/flan-t5-small",                     # CPU-friendly generator
    "rrf_k": 60,
    "top_n": 5
}

# ============================================================================
# LOAD METADATA
# ============================================================================
chunk_metadata_path = os.path.join(ARTIFACTS_DIR, "chunk_metadata.json")
with open(chunk_metadata_path, "r") as f:
    chunks_list = json.load(f)

chunk_dict = {chunk["chunk_id"]: chunk for chunk in chunks_list}

# ============================================================================
# LOAD FAISS INDEX
# ============================================================================
faiss_index_path = os.path.join(ARTIFACTS_DIR, "faiss_index.bin")
index = faiss.read_index(faiss_index_path)

# ============================================================================
# LOAD INDEX MAPPING
# ============================================================================
index_to_chunkid_path = os.path.join(ARTIFACTS_DIR, "index_to_chunkid.pkl")
with open(index_to_chunkid_path, "rb") as f:
    index_to_chunkid = pickle.load(f)

# ============================================================================
# LOAD BM25
# ============================================================================
bm25_path = os.path.join(ARTIFACTS_DIR, "bm25.pkl")
with open(bm25_path, "rb") as f:
    bm25 = pickle.load(f)

logger.info("Retrieval components loaded successfully.")

# ============================================================================
# LOAD EMBEDDING MODEL (CPU ONLY)
# ============================================================================
embedder = SentenceTransformer(config["embedding_model"], device="cpu")
logger.info("Embedding model loaded (CPU mode).")

# ============================================================================
# LOAD GENERATOR (CPU ONLY)
# ============================================================================
generator = pipeline(
    "text2text-generation",
    model=config["generator_model"],
    device=-1  # CPU
)
logger.info("Generator model loaded (CPU mode).")

# ============================================================================
# RAG SYSTEM
# ============================================================================
class RAGSystem:
    def __init__(self):
        self.rrf_k = config.get("rrf_k", 60)
        self.top_n = config.get("top_n", 5)
        self.confidence_threshold = 0.015

    # ------------------------------------------------------------------------
    # HYBRID RETRIEVAL
    # ------------------------------------------------------------------------
    def hybrid_retrieve(self, query, top_k_dense=20, top_k_sparse=20):
        # Dense retrieval
        query_embedding = embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )
        scores_dense, indices_dense = index.search(query_embedding, top_k_dense)
        dense_results = {
            index_to_chunkid[idx]: float(score)
            for idx, score in zip(indices_dense[0], scores_dense[0])
        }

        # Sparse retrieval
        tokenized_query = word_tokenize(query.lower())
        bm25_scores = bm25.get_scores(tokenized_query)
        top_sparse_indices = np.argsort(bm25_scores)[::-1][:top_k_sparse]
        sparse_results = {index_to_chunkid[i]: float(bm25_scores[i]) for i in top_sparse_indices}

        # Reciprocal Rank Fusion (RRF)
        rrf_scores = defaultdict(float)
        dense_rank = {cid: rank for rank, cid in enumerate(sorted(dense_results, key=dense_results.get, reverse=True), 1)}
        sparse_rank = {cid: rank for rank, cid in enumerate(sorted(sparse_results, key=sparse_results.get, reverse=True), 1)}
        all_chunk_ids = set(dense_results) | set(sparse_results)

        for cid in all_chunk_ids:
            r_dense = dense_rank.get(cid, top_k_dense + 1)
            r_sparse = sparse_rank.get(cid, top_k_sparse + 1)
            rrf_scores[cid] = 1 / (self.rrf_k + r_dense) + 1 / (self.rrf_k + r_sparse)

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:self.top_n]

    # ------------------------------------------------------------------------
    # GENERATION
    # ------------------------------------------------------------------------
    def generate_answer(self, query, chunk_ids):
        context = "\n\n".join(chunk_dict[cid]["text"] for cid in chunk_ids)
        prompt = f"""
Answer ONLY using the context below.
If the answer is not in the context, say you do not know.

Context:
{context}

Question:
{query}

Answer:
"""
        output = generator(prompt, max_length=180, do_sample=False)
        return output[0]["generated_text"]

    # ------------------------------------------------------------------------
    # MAIN QA
    # ------------------------------------------------------------------------
    def answer(self, query):
        start_time = time.time()
        retrieved = self.hybrid_retrieve(query)

        if not retrieved:
            return self.no_knowledge_response()

        chunk_ids = [cid for cid, _ in retrieved]
        scores = [score for _, score in retrieved]
        avg_confidence = float(np.mean(scores))

        if avg_confidence < self.confidence_threshold:
            return self.no_knowledge_response()

        answer_text = self.generate_answer(query, chunk_ids)
        # Source URLs may not exist, fallback to empty list
        source_urls = [chunk_dict[cid].get("url", "") for cid in chunk_ids]

        return {
            "answer": answer_text,
            "confidence": avg_confidence,
            "time": round(time.time() - start_time, 2),
            "source_urls": source_urls
        }

    # ------------------------------------------------------------------------
    # FALLBACK
    # ------------------------------------------------------------------------
    def no_knowledge_response(self):
        return {
            "answer": "I do not have sufficient information in the indexed knowledge base to answer this question.",
            "confidence": 0.0,
            "time": 0.0,
            "source_urls": []
        }


# Initialize RAG system
rag = RAGSystem()

# ============================================================================
# FLASK ROUTES
# ============================================================================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/query", methods=["POST"])
def query():
    data = request.get_json()
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "Empty question"}), 400

    result = rag.answer(question)
    return jsonify({"success": True, **result})


@app.route("/api/health")
def health():
    return jsonify({"status": "healthy", "timestamp": datetime.utcnow().isoformat()})


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5030)
