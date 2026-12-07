# System Architecture — Multimodal Industrial Safety Inspection Copilot

## 1. High-Level Architectural Overview

The application is designed as a modular, loosely coupled multimodal pipeline governed by typed Pydantic v2 schemas (`src/schemas.py`) and unified configuration (`src/config.py`, `configs/settings.yaml`):

```mermaid
flowchart TB
    User["Safety Engineer / Streamlit UI (app/streamlit_app.py)"]
    Facade["Unified Orchestrator (src/pipeline/copilot.py)"]
    Agent["LangChain Tool-Calling Agent (src/agent/safety_agent.py)"]

    subgraph Tools["5 LangChain Agent Tools (src/agent/tools.py)"]
        T1["1. analyze_industrial_media (OpenCV)"]
        T2["2. detect_ppe_objects (YOLO)"]
        T3["3. understand_visual_scene (VLM + CV Fusion)"]
        T4["4. retrieve_safety_procedures (FAISS RAG)"]
        T5["5. generate_inspection_report (Report Builder)"]
    end

    subgraph Vision["Computer Vision & VLM"]
        Media["OpenCV Media Pipeline (media_processor.py)"]
        YOLO["Fine-Tuned PPE YOLO (ppe_detector.py)"]
        VLM["Local VLM: SmolVLM-500M-Instruct (scene_analyzer.py)"]
    end

    subgraph Knowledge["NLP & RAG Pipeline"]
        PDF["PyMuPDF / pypdf + Recursive Splitter (document_processor.py)"]
        Emb["Sentence Transformers: BAAI/bge-small-en-v1.5"]
        FAISS["FAISS Vector Store (vector_store.py)"]
        RAG["Grounded Generation + Abstention Guard (pipeline.py)"]
    end

    LLM["Multi-Backend LangChain LLM (Local Qwen2.5 / Ollama / OpenAI-Compatible)"]

    User --> Facade
    Facade --> Agent
    Agent --> Tools
    Agent <--> LLM
    T1 --> Media
    T2 --> YOLO
    T3 --> VLM
    T3 -.-> YOLO
    T4 --> RAG
    RAG --> FAISS
    PDF --> Emb --> FAISS
    RAG <--> LLM
    T5 --> Facade
```

## 2. Core Design Principles

1. **Strict Provenance Separation**:
   - **Verified Metadata & Citations**: File paths, image/video dimensions, FPS, frame indices, and verbatim safety manual chunks with filename + page numbers.
   - **CV Predictions**: YOLO bounding boxes, class labels, and calibrated confidence scores (clearly distinct from ground truth).
   - **VLM Scene Observations**: Natural-language contextual summaries and visual Q&A responses cross-checked against YOLO outputs.
   - **Advisory Recommendations**: Safety warnings and suggested inspections explicitly requiring human EHS officer sign-off.
2. **Programmatic Model Class Verification**:
   - `verify_model_ppe_support()` audits `model.names` before inference so COCO-only checkpoints (`yolo11n.pt`) are never mistakenly treated as PPE detectors.
3. **Hallucination Guards in RAG**:
   - Cosine similarity thresholding (`score_threshold = 0.58`) triggers deterministic abstention on out-of-domain queries.
   - Grounded prompting enforces inline `[source_file, p. X]` citations and prohibits inventing OSHA rules.
4. **Swappable Open-Source First Backends**:
   - `LLM_BACKEND` supports `huggingface_local` (`Qwen/Qwen2.5-1.5B-Instruct` with native `<tool_call>` parsing), `ollama`, and `openai_compatible`.
   - `VLM_BACKEND` supports `huggingface_local` (`HuggingFaceTB/SmolVLM-500M-Instruct`), `ollama`, and `openai_compatible`.
