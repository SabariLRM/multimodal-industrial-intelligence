# Technical Interview Preparation Guide

**Project:** Multimodal Industrial Safety Inspection Copilot Using Computer Vision, Vision-Language Models, RAG, and AI Agents

---

## 1. Complete Architecture & End-to-End Data Flow

1. **Ingestion & Media Layer (`src/vision/media_processor.py`)**:
   - Validates image/video extensions and decodes files via OpenCV (`cv2`).
   - Images pass through aspect-preserving resizing and bounding-box rendering.
   - Videos are sampled at configurable `video_sample_fps` (capped at `max_video_frames`) into indexed keyframes with millisecond-accurate timestamps, inspected frame-by-frame, and re-encoded into annotated `.mp4` streams.
2. **PPE Object Detection (`src/vision/ppe_detector.py`, `src/vision/train_yolo.py`)**:
   - Audits `model.names` before inference (`verify_model_ppe_support`) so COCO-only checkpoints (`yolo11n.pt`) are never blindly assumed to detect PPE.
   - Fine-tuned YOLO11n predicts 12 industrial safety classes (`helmet`, `vest`, `gloves`, `boots`, `ear-protection`, `glasses`, `mask`, `no-helmet`, `no-gloves`, `no-vest`, `person`, `forklift`) and aggregates counts into an advisory `PPEComplianceSummary` with `requires_human_verification=True`.
3. **Vision-Language Scene Understanding (`src/vlm/scene_analyzer.py`)**:
   - Uses `AutoModelForImageTextToText` (`HuggingFaceTB/SmolVLM-500M-Instruct` by default, with `ollama` and `openai_compatible` backends) to generate factual scene descriptions and answer visual safety questions.
   - Fuses VLM observations with YOLO bounding-box detections in `_fuse_cv_and_vlm_findings()`, explicitly keeping model predictions separate from verified metadata.
4. **Document Ingestion & Chunking (`src/nlp/document_processor.py`)**:
   - Ingests public-domain OSHA PDFs (`OSHA 3151`, `OSHA 2202`) and user-uploaded SOPs via PyMuPDF (`pymupdf`) with `pypdf` fallback.
   - Cleans hyphenation line-breaks and running page-number noise, then chunks with `RecursiveCharacterTextSplitter`, preserving `source_file`, `document_title`, `page_number`, `chunk_id`, and character offsets.
5. **RAG Pipeline (`src/rag/vector_store.py`, `src/rag/pipeline.py`)**:
   - Encodes chunks with normalized `BAAI/bge-small-en-v1.5` embeddings into a persisted `FAISS` `IndexFlatIP` (maximum inner product = exact cosine similarity).
   - Supports Similarity and Maximal Marginal Relevance (`MMR`) search, configurable `top_k` and `score_threshold`, and two-stage hallucination guards (cosine-threshold abstention + grounded inline citation prompting).
6. **Multi-Backend LLM & LangChain Tool-Calling Agent (`src/llm/provider.py`, `src/agent/tools.py`, `src/agent/safety_agent.py`)**:
   - `LocalQwenToolCallingChatModel` wraps local `Qwen/Qwen2.5-1.5B-Instruct` in a LangChain `BaseChatModel` with `bind_tools()`, OpenAI tool schema injection into Qwen's chat template, and `<tool_call>` JSON parsing.
   - `create_agent` (LangChain v1 / LangGraph) orchestrates 5 tools (`analyze_industrial_media`, `detect_ppe_objects`, `understand_visual_scene`, `retrieve_safety_procedures`, `generate_inspection_report`) with `ModelCallLimitMiddleware`.
7. **Unified Orchestrator & Streamlit Frontend (`src/pipeline/copilot.py`, `app/streamlit_app.py`)**:
   - Shares one `IndustrialSafetyCopilot` instance across CLI, evaluations, and a 6-page Streamlit interface with interactive thresholds, manual upload/indexing, agent execution traces, and Markdown/JSON report downloads.

---

## 2. Technology Stack Rationale

| Technology | Role | Why Chosen |
|---|---|---|
| **Python 3.11 + Pydantic v2** | Core language & schemas | Mature ML wheel support + strict schema validation across CV/VLM/RAG boundaries |
| **PyTorch (MPS/CUDA/CPU)** | Deep learning runtime | Unified tensor backend for YOLO, Sentence Transformers, SmolVLM, and Qwen2.5 |
| **OpenCV (`cv2`)** | Image/video preprocessing & rendering | Deterministic video frame sampling, resizing, bounding box annotation, and MP4 encoding |
| **Ultralytics YOLO11n** | Real-time PPE detection | Fast single-stage anchor-free detector (~6 MB weights); fine-tunes rapidly on M4 MPS |
| **SmolVLM-500M-Instruct** | Local Vision-Language Model | Apache 2.0, ~968 MB weights, standard `AutoModelForImageTextToText` API, runs on CPU/MPS |
| **PyMuPDF + `pypdf`** | PDF extraction | Fast layout-faithful page-level extraction with pure-Python fallback |
| **BAAI/bge-small-en-v1.5** | Dense embeddings | Strong MTEB retrieval quality at 384 dims (~133 MB), low latency (~25 ms/query) |
| **FAISS (`IndexFlatIP`)** | Vector index | Zero-server exact inner-product search on normalized embeddings with local disk persistence |
| **Qwen2.5-1.5B-Instruct** | Local tool-calling LLM | Apache 2.0, native `<tool_call>` template support, fits comfortably in 24 GB unified memory |
| **LangChain v1 (`create_agent`)** | Agent framework | Production LangGraph-backed tool loop with `ModelCallLimitMiddleware` |
| **Streamlit** | Web UI | Rapid interactive multimodal dashboard (media upload, sliders, dataframes, downloads) |
| **Docker** | Packaging | Reproducible Linux containerization with OpenCV/PyMuPDF system libs and healthcheck |

---

## 3. Core ML / DL / CV / NLP / LLM / RAG Concepts Used

- **IoU, Precision, Recall, mAP@50 & mAP@50-95**: Object detection matching via Intersection-over-Union thresholds; Precision = TP/(TP+FP), Recall = TP/(TP+FN), AP = area under Precision-Recall curve, mAP@50-95 averages AP across IoU 0.50 to 0.95 (step 0.05).
- **Non-Maximum Suppression (NMS)**: Removes duplicate overlapping predicted boxes using confidence ranking and IoU thresholding (`iou_threshold=0.45`).
- **Fine-Tuning vs Zero-Shot Transfer**: COCO-pretrained YOLO only knows `person`, not `helmet` or `no-vest`; fine-tuning replaces/adapts the detection head to the 12-class PPE domain.
- **Cosine Similarity vs L2 Distance in FAISS**: With L2-normalized embeddings ($\|u\|_2 = \|v\|_2 = 1$), inner product equals cosine similarity directly, avoiding arbitrary unbounded L2 scales.
- **Maximal Marginal Relevance (MMR)**: Balances query relevance with inter-passage diversity ($\lambda \cdot \text{sim}(q, d) - (1-\lambda)\max_{d' \in S}\text{sim}(d, d')$) to reduce redundant chunks from adjacent PDF pages.
- **Chunk Size / Overlap Trade-off**: `700` chars with `120` overlap preserves complete OSHA bullet rules without splitting sentences across boundaries while keeping embeddings focused.
- **Hallucination Mitigation (Abstention + Grounding)**: Thresholding retrieval similarity (`score_threshold = 0.58`) blocks out-of-domain prompts before generation; explicit system instructions enforce `[source_file, p. X]` citations.
- **Tool Calling (`bind_tools` + `ToolNode`)**: Injecting JSON schemas into the LLM chat template produces structured `<tool_call>` payloads parsed into `AIMessage.tool_calls`, executed deterministically, and fed back as `ToolMessage`.

---

## 4. Technical Trade-Offs & Limitations

1. **Lightweight Local Models vs Frontier APIs**: `YOLO11n` (~2.6M params), `SmolVLM-500M-Instruct`, and `Qwen2.5-1.5B-Instruct` enable offline privacy and zero API cost, at the expense of lower accuracy on small/occluded PPE or complex multi-hop agent planning compared to `YOLOv8m/YOLO11m` or `GPT-4o` / `Qwen2.5-7B`.
2. **Dense-Only Retrieval**: FAISS dense search excels at semantic phrasing ("headgear" -> "hard hat") but can rank exact OSHA section codes (`1926.951`) slightly lower than hybrid BM25 + dense + cross-encoder reranking.
3. **Frame-Independent Video Processing**: Video inspection samples keyframes independently rather than running multi-object tracking (ByteTrack/BoT-SORT), so worker counts across frames represent frame-level instances rather than deduplicated unique workers.
4. **Advisory Governance Constraint**: Computer vision false positives/negatives from lighting, motion blur, or occlusion mean predictions must never trigger automated punitive actions without human safety officer verification.

---

## 5. 32 Project-Specific Interview Questions & Answers

1. **Why couldn't you just use pretrained YOLOv8/YOLO11 out of the box for PPE detection?**
   COCO's 80 classes include `person`, `car`, `truck`, etc., but omit `helmet`, `vest`, `gloves`, `no-helmet`, and `no-vest`. Our `verify_model_ppe_support()` utility explicitly audits `model.names` at load time to prove COCO lacks PPE classes and enforce fine-tuning on `construction-ppe`.
2. **How did you prevent train/validation/test leakage when preparing the Construction-PPE dataset?**
   In `src/vision/dataset_prep.py`, original `train` images remain strictly in `train`, while the unseen `val` pool is deterministically split (`seed=42`) into disjoint `val` (for early stopping/selection) and held-out `test` (used only for final `eval_detection.py` reporting).
3. **Why include negative classes (`no-helmet`, `no-vest`, `no-gloves`) instead of only positive PPE classes?**
   Detecting a helmet alone cannot distinguish "worker without helmet" from "occluded head" or "confidence just below threshold." Explicit `no-helmet` / `no-vest` classes give the detector direct visual supervision for missing gear while still flagging those outputs as unverified candidates.
4. **How does your video pipeline prevent redundant computation and OOM errors on long CCTV clips?**
   `extract_video_frames()` in `src/vision/media_processor.py` samples at `video_sample_fps` (default 1.0 FPS) and dynamically widens the step interval if `total_frames // step > max_video_frames` (16), bounding latency and memory cleanly.
5. **What is the difference between mAP@50 and mAP@50-95 in your PPE evaluation, and which matters more for small objects like gloves or glasses?**
   mAP@50 evaluates detection at IoU $\ge 0.50$, whereas mAP@50-95 averages AP across 10 thresholds (0.50 to 0.95). Small objects (`gloves`, `glasses`, `ear-protection`) suffer steep IoU penalties from tiny pixel shifts, making mAP@50-95 much stricter and more sensitive to localization jitter than mAP@50.
6. **Why integrate a VLM alongside YOLO if YOLO already detects PPE classes?**
   YOLO outputs fixed closed-set bounding boxes without relational or environmental reasoning. The VLM (`SmolVLM-500M-Instruct`) captures open-ended scene context—such as workers standing on scaffolds, working near edges, or forklift proximity—and supports arbitrary visual Q&A.
7. **How do you fuse YOLO and VLM outputs without causing cross-modal hallucinations?**
   `SceneAnalyzer.analyze_scene()` passes YOLO's formatted bounding boxes and confidence scores into the VQA prompt as "unverified model outputs" and outputs a `SceneUnderstandingResult` with separate fields (`verified_cv_detections`, `vlm_visual_observations`, `fused_advisory_findings`) plus an explicit verification disclaimer.
8. **How did you handle `transformers` v5 API changes for VLMs?**
   `transformers 5.x` deprecated `AutoModelForVision2Seq` in favor of `AutoModelForImageTextToText`. Our VLM loader uses `AutoModelForImageTextToText` + `AutoProcessor` and `dtype=` so it remains compatible with modern Transformers releases.
9. **Why extract PDFs page-by-page using PyMuPDF instead of reading a whole PDF into one string?**
   Page-level extraction preserves exact `page_number` metadata on every chunk, enabling verifiable `[source_file, p. X]` citations so a safety officer can open the exact regulatory page rather than searching an 80-page manual.
10. **What PDF text-cleaning issues did you encounter in real OSHA manuals and how did you fix them?**
    Multi-column layouts and line wraps split words across hyphens (`protec-\ntion`) and inject isolated page numbers (`12`, `Page 3 of 10`). `clean_extracted_text()` rejoins hyphenated line breaks via regex and filters standalone page-number lines while preserving paragraph boundaries.
11. **Why choose `BAAI/bge-small-en-v1.5` over larger 1024-dim embedding models?**
    `bge-small-en-v1.5` has 33M parameters (384 dims), encodes chunks and queries in ~10–25 ms on Apple M4 MPS/CPU, and delivers strong semantic retrieval accuracy on OSHA terminology with minimal memory footprint.
12. **Why configure FAISS with `DistanceStrategy.MAX_INNER_PRODUCT` and `normalize_embeddings=True`?**
    Normalized unit vectors ensure inner product equals exact cosine similarity bounded in `[-1, 1]` (clamped to `[0, 1]` for relevance scoring), making `score_threshold` calibration consistent and interpretable.
13. **How did you calibrate `RAG_SCORE_THRESHOLD`?**
    Empirically using `evaluation/eval_rag.py`: out-of-domain queries scored `0.488–0.523` cosine similarity against the OSHA index while relevant in-domain OSHA queries scored `0.78+`. Setting `score_threshold = 0.58` cleanly blocks out-of-domain prompts without rejecting valid safety matches.
14. **Explain how your RAG pipeline prevents hallucinations at two separate stages.**
    Stage 1 (pre-generation): if `max_score < score_threshold`, `SafetyRAGPipeline.answer()` abstains immediately without calling the LLM. Stage 2 (post-generation): the system prompt mandates `[source_file, p. X]` citations and explicit refusal wording if evidence is missing, and the response checks citation presence.
15. **When should a user switch `search_type` from `similarity` to `mmr`?**
    When adjacent chunks from the same PDF page repeat near-identical sentences (`similarity` returns 3 chunks from page 19), `mmr` (`lambda_mult=0.6`) penalizes redundancy to surface complementary passages across multiple pages/manuals.
16. **How did you enable LangChain tool calling on a local open-source Hugging Face model (`Qwen2.5-1.5B-Instruct`) without an API?**
    `LocalQwenToolCallingChatModel` extends `BaseChatModel`, converts LangChain `@tool` schemas via `convert_to_openai_tool()`, injects them into `tokenizer.apply_chat_template(..., tools=...)`, and parses `<tool_call>{...}</tool_call>` JSON blocks into standard LangChain `AIMessage(tool_calls=...)` objects.
17. **Why use LangChain v1 `create_agent` instead of legacy `AgentExecutor`?**
    In LangChain 1.x, `create_agent` compiles into a LangGraph execution graph and supports built-in middleware such as `ModelCallLimitMiddleware` to cap agent loops cleanly without fragile prompt-scratchpad parsing.
18. **How do your 5 tools share intermediate results without re-running expensive YOLO or VLM inference?**
    `build_safety_tools(ctx)` binds all 5 `@tool` functions to a shared `AgentSessionContext` holding `media_metadata_cache`, `cv_cache`, `vlm_cache`, `rag_cache`, and `tool_traces`. When `generate_inspection_report` runs after `detect_ppe_objects`, it reuses cached detections and citations.
19. **What happens if the agent passes a nonexistent file path or corrupt image to a tool?**
    Every tool wraps execution in `try/except`, records a `"error"` `ToolExecutionTrace` with latency and error details, and returns a structured JSON error string so the agent graph recovers gracefully instead of crashing.
20. **How did you avoid loading Qwen2.5-1.5B-Instruct twice in memory when both RAG and the Agent use an LLM?**
    Initial runs caught two weight loads (6 GB instead of 3 GB). We introduced `_HF_LLM_CACHE` keyed by `(model_id, device)` in `src/llm/provider.py` and shared `self._chat_model` across `SafetyInspectionAgent`, `SafetyRAGPipeline`, and `IndustrialSafetyCopilot`.
21. **How did you distinguish verified facts from model predictions in your `InspectionReport` schema?**
    `InspectionReport` explicitly separates `verified_inputs_and_metadata` (file dimensions, frame counts), `cv_predictions` (YOLO outputs + confidences), `vlm_scene_observations`, `regulatory_citations` (source + page + similarity), and `advisory_recommendations`, with `human_verification_required: bool = True`.
22. **Why did `HF_HUB_DISABLE_XET=1` become important during Hugging Face model setup?**
    `huggingface_hub` 2.x enables `hf_xet` by default, which stalled on zero-byte `.incomplete` downloads on our environment. Setting `HF_HUB_DISABLE_XET=1` in `src/config.py`, `.env.example`, and `Dockerfile` ensures reliable standard HTTP range downloads.
23. **How did you make dataset downloads resilient on unreliable connections?**
    `download_construction_ppe()` writes to a `.part` file, detects partial downloads, sends HTTP `Range: bytes=<offset>-` headers on retries, and verifies `zipfile.is_zipfile()` before finalizing `construction-ppe.zip`.
24. **How do you evaluate RAG retrieval quality quantitatively without relying solely on LLM vibes?**
    `evaluation/eval_rag.py` measures deterministic retrieval metrics over curated OSHA queries: `Recall@K` (keyword/fact coverage), `Precision@K` (relevant chunk ratio), `MRR` (first relevant rank), `citation_correctness`, and out-of-domain `abstention_accuracy`.
25. **How do you measure LLM answer relevance and groundedness in `eval_llm.py`?**
    Using embedding cosine similarity between query and answer (`answer_relevance_cosine`), max cosine similarity between generated answer and retrieved source passages (`context_groundedness_cosine`), plus programmatic verification of inline `[source, p. X]` citations.
26. **What metrics evaluate your AI Agent in `eval_agent.py`?**
    Tool selection accuracy (whether the agent selected expected tool(s) per intent), tool execution success rate (`status == "success"` with `response.success`), and end-to-end orchestration latency.
27. **Why use Streamlit `@st.cache_resource` for `IndustrialSafetyCopilot` in `app/streamlit_app.py`?**
    Streamlit reruns the script top-to-bottom on every widget interaction. Caching `IndustrialSafetyCopilot` with `@st.cache_resource` prevents reloading multi-gigabyte PyTorch/FAISS models on every button click or slider change.
28. **How are API credentials and deployment configurations secured?**
    `src/config.py` loads secrets strictly from environment variables / `.env` (excluded via `.gitignore` and `.dockerignore`), while `.env.example` documents safe placeholders with zero hardcoded credentials.
29. **How would you deploy this system if a factory wanted higher throughput or multi-camera RTSP streams?**
    Decouple `PPEDetector` and `VLM` behind FastAPI/vLLM microservices, export YOLO to TensorRT/ONNX, sample RTSP streams via worker queues, replace local FAISS `IndexFlatIP` with Qdrant/Milvus + hybrid BM25, and add object tracking (ByteTrack) to deduplicate workers over time.
30. **Why did you switch `pymupdf` imports from `fitz` to `pymupdf`?**
    PyMuPDF 2.x emits a `FutureWarning` deprecating the legacy `fitz` namespace; updating to `import pymupdf` ensures forward compatibility and clean test logs.
31. **What happens if a user uploads a brand-new factory SOP PDF via the Streamlit UI?**
    `SafetyRAGPipeline.ingest_single_file()` extracts cleaned page-tagged chunks, embeds them with `BAAI/bge-small-en-v1.5`, appends them to the live FAISS index, updates `index_manifest.json`, and persists to disk immediately without losing existing OSHA manuals.
32. **What is the most important ethical/operational safeguard in this project?**
    Treating every computer vision, VLM, and LLM output strictly as an advisory inspection aid requiring human EHS verification—never as an autonomous disciplinary or regulatory violation determination.

---

## 6. Measured Benchmark Results (Verified on Apple M4 `mps`)

- **Object Detection (Held-Out Test Split, `n=100` images / `1,484` boxes):**
  - Baseline COCO `yolo11n.pt`: `supports_core_ppe = False` (only `person` supported; 11 PPE/equipment classes missing).
  - Fine-tuned `ppe_yolo11n_best.pt` (20 epochs): **Precision `0.8327`**, **Recall `0.6997`**, **mAP@50 `0.7450`**, **mAP@50-95 `0.5301`** (~`6.3 ms` inference/image).
- **RAG Retrieval (`BAAI/bge-small-en-v1.5`, `FAISS` `IndexFlatIP`, 383 OSHA chunks, `top_k=4`, `threshold=0.58`):**
  - Similarity Search: **Recall@4 `1.0000`**, **Precision@4 `0.8250`**, **MRR `0.9500`**, **Citation Correctness `1.0000`**, **OOD Abstention `1.0000`** (`25.29 ms` mean latency).
  - MMR (`lambda=0.6`): **Recall@4 `0.8383`**, **Precision@4 `0.6750`**, **MRR `0.9333`** (`35.31 ms` mean latency).
- **LLM Answer Relevance & Groundedness (`Qwen/Qwen2.5-1.5B-Instruct`):**
  - **Mean Answer Relevance (Cosine):** `0.8799`, **Mean Context Groundedness (Cosine):** `0.8979`, **Citation Inclusion Rate:** `1.0000`, **OOD Abstention Rate:** `1.0000`.
- **AI Agent (`create_agent` across 6 scenarios covering all 5 tools):**
  - **Tool Selection Accuracy:** `1.0000` (`6/6`), **Execution Success Rate:** `1.0000` (`6/6`), **Mean Latency:** `21,138.09 ms`.
- **End-to-End Application (`mps`):**
  - **Mean Full Inspection Latency (CV + VLM + RAG + Report):** `13,195.11 ms`; **Video CV (`6` frames):** `265.11 ms`; **Error Handling Checks:** `5 / 5` passed.

---

## 7. Resume-Ready Project Description

**Multimodal Industrial Safety Inspection Copilot** | *Python, PyTorch, OpenCV, YOLO11, Hugging Face Transformers, LangChain, FAISS, Streamlit, Docker*
- Built an end-to-end industrial safety inspection system integrating OpenCV image/video frame pipelines, a fine-tuned 12-class YOLO11 PPE detector (verifying COCO class gaps prior to training), and local SmolVLM scene understanding with explicit prediction vs. observation provenance separation.
- Implemented a PDF/text ingestion and RAG pipeline (`PyMuPDF`, `BAAI/bge-small-en-v1.5`, `FAISS`) preserving page-level citations and enforcing similarity-threshold abstention guards against hallucinations.
- Engineered a multi-backend LangChain v1 (`create_agent`) tool-calling agent supporting local `Qwen2.5-1.5B-Instruct` `<tool_call>` parsing, Ollama, and OpenAI-compatible APIs to orchestrate 5 inspection tools and export structured Markdown/JSON safety reports in a Dockerized Streamlit application with automated CV, RAG, LLM, and Agent evaluation suites.
