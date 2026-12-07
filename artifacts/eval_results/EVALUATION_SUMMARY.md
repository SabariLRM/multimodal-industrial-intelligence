# Evaluation Summary (Measured Results)

## 1. Object Detection (YOLO PPE Model — Held-Out Test Split)
- **Weights:** `/Users/user45/Documents/mof feature extractor model/industrial-safety-copilot/artifacts/models/ppe_yolo11n_best.pt`
- **Precision:** `0.8327`
- **Recall:** `0.6997`
- **mAP@50:** `0.7450`
- **mAP@50-95:** `0.5301`

## 2. RAG Retrieval Benchmark
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Mean Recall@4:** `1.0000`
- **Mean Precision@4:** `0.8250`
- **MRR:** `0.9500`
- **Citation Correctness:** `1.0000`
- **Abstention Accuracy:** `1.0000`

## 3. LLM Answer Relevance & Groundedness
- **LLM Backend:** `huggingface_local:Qwen/Qwen2.5-1.5B-Instruct`
- **Mean Answer Relevance (Cosine):** `0.8799`
- **Mean Context Groundedness (Cosine):** `0.8979`
- **Citation Inclusion Rate:** `1.0000`
- **OOD Abstention Rate:** `1.0000`

## 4. AI Agent (LangChain Tool-Calling)
- **Scenarios Tested:** `6`
- **Tool Selection Accuracy:** `1.0000`
- **Execution Success Rate:** `1.0000`
- **Mean Latency:** `21138.09 ms`

## 5. End-to-End Application Latency & Error Handling
- **Device:** `mps`
- **Mean Full Inspection Latency:** `13195.11 ms`
- **Error Handling Checks Passed:** `5 / 5`
