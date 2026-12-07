# Multimodal Industrial Safety Inspection Copilot

**An end-to-end multimodal AI application combining Computer Vision (YOLO11), Vision-Language Models (`SmolVLM-500M-Instruct`), Retrieval-Augmented Generation (`FAISS` + `BAAI/bge-small-en-v1.5`), and a 5-tool LangChain v1 Agent (`Qwen2.5-1.5B-Instruct`) inside a Dockerized Streamlit workbench.**

> **Safety Governance Notice:** All computer vision detections, VLM scene observations, and LLM/RAG recommendations are advisory predictions requiring verification by a qualified EHS / safety inspector and do not constitute confirmed regulatory violations.

---

## Key Features

- **OpenCV Image & Video Pipeline:** Validates and processes factory images and MP4/AVI/MOV walkthrough clips with configurable frame sampling (`video_sample_fps`, `max_video_frames`), bounding-box annotation, and MP4 encoding (`src/vision/media_processor.py`).
- **Programmatic Model Class Verification & Fine-Tuned YOLO11 PPE Detector:** Audits COCO `yolo11n.pt` (`verify_model_ppe_support`) to prove it lacks PPE classes, then fine-tunes on the 12-class Construction-PPE dataset (`helmet`, `gloves`, `vest`, `boots`, `ear-protection`, `glasses`, `mask`, `no-helmet`, `no-gloves`, `no-vest`, `person`, `forklift`) (`src/vision/train_yolo.py`, `src/vision/ppe_detector.py`).
- **VLM Scene Understanding & CV–VLM Fusion:** Uses `HuggingFaceTB/SmolVLM-500M-Instruct` (`AutoModelForImageTextToText` in `bfloat16`) for scene summarization and visual Q&A, fusing outputs with YOLO detections while flagging cross-modal discrepancies (`src/vlm/scene_analyzer.py`).
- **Page-Preserving PDF/Text Ingestion & Grounded RAG:** Cleans and chunks public-domain OSHA manuals (`OSHA 3151`, `OSHA 2202`) via PyMuPDF (`pymupdf`) with `source_file` and `page_number` citations, `BAAI/bge-small-en-v1.5` embeddings, persisted `FAISS` (`IndexFlatIP`), Similarity/MMR retrieval, and cosine-threshold hallucination abstention (`src/nlp/document_processor.py`, `src/rag/`).
- **5-Tool LangChain v1 Agent:** Orchestrates `analyze_industrial_media`, `detect_ppe_objects`, `understand_visual_scene`, `retrieve_safety_procedures`, and `generate_inspection_report` via `langchain.agents.create_agent` with `ModelCallLimitMiddleware` and native local Qwen2.5 `<tool_call>` parsing (`src/agent/`, `src/llm/provider.py`).
- **6-Workspace Streamlit Frontend & Structured Export:** Home Dashboard, PPE Inspection (Image & Video), Visual Q&A (VLM + CV Fusion), Knowledge Base Management, AI Agent & RAG Q&A (with live tool traces), and Markdown/JSON Inspection Report Export (`app/streamlit_app.py`).

---

## Project Architecture

```mermaid
flowchart TB
    UI["Streamlit Frontend (app/streamlit_app.py)"]
    Facade["Unified Orchestrator (src/pipeline/copilot.py)"]
    Agent["LangChain create_agent + ModelCallLimitMiddleware (src/agent/safety_agent.py)"]

    subgraph Tools["5 Agent Tools (src/agent/tools.py)"]
        T1["analyze_industrial_media"]
        T2["detect_ppe_objects"]
        T3["understand_visual_scene"]
        T4["retrieve_safety_procedures"]
        T5["generate_inspection_report"]
    end

    CV["OpenCV + Fine-Tuned YOLO11n (src/vision/)"]
    VLM["SmolVLM-500M-Instruct + CV Fusion (src/vlm/)"]
    NLP["PyMuPDF + Recursive Splitter (src/nlp/)"]
    FAISS["FAISS IndexFlatIP + BAAI/bge-small-en-v1.5 (src/rag/)"]
    LLM["Local Qwen2.5-1.5B-Instruct / Ollama / OpenAI-Compatible (src/llm/)"]

    UI --> Facade
    Facade --> Agent
    Agent --> Tools
    Agent <--> LLM
    T1 --> CV
    T2 --> CV
    T3 --> VLM
    T4 --> FAISS
    NLP --> FAISS
    FAISS <--> LLM
    T5 --> Facade
```

For detailed design patterns and data schemas, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Dataset & Models

### Datasets
- **Visual Dataset:** [Ultralytics Construction-PPE](https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip) (**CC BY 4.0**), YOLO normalized bounding-box format across 12 classes:
  - Prepared into non-overlapping splits (`seed=42`): **800 `train`** (`11,902` boxes), **100 `val`** (`1,477` boxes), **100 `test`** (`1,484` boxes) — `1,000` valid images, `14,863` total annotations, `0` corrupt files.
- **Safety Manuals Corpus:** Public-domain U.S. OSHA publications (`osha3151_personal_protective_equipment.pdf` — 46 pages / 142 chunks; `osha2202_construction_industry_digest.pdf` — 79 pages / 241 chunks), indexed into **383** citation-tagged chunks.

### Models (Open-Source Local Defaults + Configurable Backends)
| Component | Default Local Model | License | Swappable Alternatives (`.env`) |
|---|---|---|---|
| **Object Detection** | Fine-tuned `yolo11n.pt` (2.6M params) | AGPL-3.0 (Ultralytics) | Custom YOLO checkpoints (`YOLO_WEIGHTS_PATH`) |
| **Vision-Language** | `HuggingFaceTB/SmolVLM-500M-Instruct` | Apache 2.0 | `SmolVLM-Instruct`, Ollama (`llava:7b`), OpenAI-compatible |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (384 dims) | MIT | Any Sentence Transformer (`EMBEDDING_MODEL_ID`) |
| **LLM & Agent** | `Qwen/Qwen2.5-1.5B-Instruct` | Apache 2.0 | Ollama (`qwen2.5:3b`), OpenAI-compatible APIs |

---

## Visual Outputs & Exploratory Analysis

| Dataset Class Distribution | YOLO11n Training Curves |
|---|---|
| ![Class Distribution](docs/images/class_distribution.png) | ![Training Curves](docs/images/yolo_training_curves.png) |

| Ground-Truth Training Samples | Sample PPE Detection Output |
|---|---|
| ![Sample Grid](docs/images/sample_annotated_grid.png) | ![PPE Detection](docs/images/sample_ppe_detection.jpg) |

---

## Evaluation Methodology & Measured Results

All benchmarks below were executed directly via [`evaluation/run_all.py`](evaluation/run_all.py) on Apple M4 (`mps`) using the held-out test split, OSHA PDFs, and local open-source models (results saved in [`artifacts/eval_results/`](artifacts/eval_results/EVALUATION_SUMMARY.md)).

### 1. Object Detection (`evaluation/eval_detection.py`)
- **COCO Pretrained Audit (`yolo11n.pt`):** `supports_core_ppe = false` (supports only `person`; missing all 11 PPE/equipment classes).
- **Fine-Tuned PPE Model (`ppe_yolo11n_best.pt`, 20 epochs, held-out `test` split `n=100` images / `1,484` boxes):**
  - **Precision:** `0.8327` | **Recall:** `0.6997` | **mAP@50:** `0.7450` | **mAP@50-95:** `0.5301`
  - Key class mAP@50: `ear-protection` (`0.9259`), `glasses` (`0.9102`), `vest` (`0.8909`), `gloves` (`0.8022`), `person` (`0.7903`), `helmet` (`0.7871`), `boots` (`0.7394`), `no-vest` (`0.7275`), `forklift` (`0.6992`), `no-gloves` (`0.6792`), `mask` (`0.5900`), `no-helmet` (`0.3982`).

### 2. RAG Retrieval (`evaluation/eval_rag.py`)
Evaluated on 10 curated OSHA compliance queries and 3 out-of-domain queries (`top_k=4`, `score_threshold=0.58`):

| Strategy | Recall@4 | Precision@4 | MRR | Citation Correctness | OOD Abstention | Mean Latency |
|---|---|---|---|---|---|---|
| **Similarity** | `1.0000` | `0.8250` | `0.9500` | `1.0000` | `1.0000` | `25.29 ms` |
| **MMR (`lambda=0.6`)** | `0.8383` | `0.6750` | `0.9333` | `1.0000` | `1.0000` | `35.31 ms` |

### 3. LLM Relevance & Groundedness (`evaluation/eval_llm.py`)
Evaluated with `Qwen/Qwen2.5-1.5B-Instruct` on 5 in-domain queries and 2 out-of-domain prompts:
- **Mean Answer Relevance (Cosine):** `0.8799`
- **Mean Context Groundedness (Cosine):** `0.8979`
- **Citation Inclusion Rate:** `1.0000`
- **OOD Abstention Rate:** `1.0000`

### 4. AI Agent Tool Calling (`evaluation/eval_agent.py`)
Evaluated across 6 scenarios exercising all 5 tools (`analyze_industrial_media`, `detect_ppe_objects`, `understand_visual_scene`, `retrieve_safety_procedures`, `generate_inspection_report`):
- **Tool Selection Accuracy:** `1.0000` (`6 / 6`)
- **Execution Success Rate:** `1.0000` (`6 / 6`)
- **Mean Orchestration Latency:** `21,138.09 ms`

### 5. End-to-End Application Latency & Error Handling (`evaluation/eval_system.py`)
- **Mean Full Inspection Latency (Image + CV + VLM + RAG + Report on `mps`):** `13,195.11 ms` (`CV ~72–137 ms`, `VLM ~5.7–6.4 s`, `RAG ~7.0 s`)
- **Video CV Sampling (`sample_site_walkthrough.mp4`, 6 keyframes):** `265.11 ms` (`60` detections)
- **Error Handling Verification (missing file, corrupt bytes, bad extension, empty RAG/agent queries):** `5 / 5` passed gracefully

---

## Example Queries & Outputs

### Example 1 — Multimodal Inspection Report (`INSP-E06C4DA0`)
Input: `data/sample_media/sample_site_2.jpg` (`2048x1360` warehouse scene)
- **YOLO Predictions (`71.51 ms`):** `1` `person` (`conf=0.84`), `2` `vest` (`0.68`, `0.62`), `5` `glasses` (`0.65–0.83`), `0` `helmet`
- **VLM Observation (`5,733.66 ms`):** *"The image depicts a large, industrial warehouse or storage facility... One worker is seen on the left side of the image, operating a forklift... Another worker is wearing a yellow safety vest..."*
- **RAG Citations (`6,992.19 ms`):** Cited `OSHA 3151 - Personal Protective Equipment` (`p. 6`, `p. 18`, `p. 4`, `p. 42`, max similarity `0.8141`)
- **Cross-Modal Advisory Flag:** *`[Cross-Modal Discrepancy Check] VLM narrative referenced head protection/hard hat while YOLO detected 0 'helmet' boxes. Human verification required to resolve potential VLM hallucination vs. CV miss.`*

### Example 2 — Grounded RAG Query
- **Query:** *"What high-visibility clothing colors and garments are required for construction flaggers?"*
- **Output Excerpt:** *"According to the Safety Manual excerpt [Source: OSHA 2202 - Construction Industry Digest | File: osha2202_construction_industry_digest.pdf | Page: 29], high-visibility clothing for daytime construction flaggers should be orange, yellow, strong yellow-green, or fluorescent versions..."*

---

## Quickstart (Local & Docker)

### 1. Local Setup (Python 3.11+)
```bash
git clone https://github.com/SabariLRM/multimodal-industrial-intelligence.git
cd multimodal-industrial-intelligence
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
cp .env.example .env
```

### 2. Prepare Dataset, Fine-Tune YOLO & Build OSHA Knowledge Base
```bash
# Download Construction-PPE, split train/val/test, generate EDA plots
python -m src.vision.dataset_prep

# Audit COCO classes and fine-tune YOLO11n PPE detector
python -m src.vision.train_yolo --epochs 20 --batch 16 --imgsz 640

# Run full pytest suite and all Step 10 evaluations
pytest
python evaluation/run_all.py
```

### 3. Launch the Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

### 4. Run via Docker (Linux / Cloud)
```bash
docker build -t industrial-safety-copilot:latest .
docker run --rm -p 8501:8501 --env-file .env.example industrial-safety-copilot:latest
```
*(Optional: mount `./data` and `./artifacts` with `-v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts` to persist uploaded manuals and reports.)*

---

## Limitations & Future Improvements

1. **Small & Occluded Missing-PPE Classes:** `no-helmet` achieved `mAP@50 = 0.3982` due to fewer training samples (`265` boxes) and small head regions. Future improvements include higher-resolution tiling/SAHI, training `YOLO11s/m`, and class-weighted focal tuning.
2. **Frame-Independent Video Counting:** Video inspection samples keyframes independently rather than tracking identities across frames. Adding ByteTrack or BoT-SORT will enable unique worker deduplication over time.
3. **Dense-Only Vector Retrieval:** Adding hybrid BM25 + dense FAISS retrieval with a cross-encoder reranker (`BAAI/bge-reranker-base`) will improve exact CFR section code lookups (`29 CFR 1926.951`).
4. **Compact Local VLM/LLM Capacity:** Local 500M/1.5B models preserve offline privacy and low memory usage, while production deployments can swap `VLM_BACKEND` / `LLM_BACKEND` in `.env` to `Qwen2.5-VL-7B`, Ollama, or vLLM-hosted models for stronger multi-step reasoning.
5. **Human-in-the-Loop Governance:** Computer vision and generative outputs remain strictly advisory until signed off by a qualified EHS inspector.

---

## Documentation
- [System Architecture](docs/ARCHITECTURE.md)
- [Technical Interview Preparation Guide (Concepts, Trade-Offs, 32 Q&As)](docs/INTERVIEW_PREP.md)
- [Measured Evaluation Summary](artifacts/eval_results/EVALUATION_SUMMARY.md)
