"""Streamlit frontend for the Multimodal Industrial Safety Inspection Copilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_settings
from src.nlp.document_processor import download_public_manuals
from src.pipeline.copilot import IndustrialSafetyCopilot

st.set_page_config(
    page_title="Industrial Safety Inspection Copilot",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing Industrial Safety Copilot services...")
def get_copilot() -> IndustrialSafetyCopilot:
    return IndustrialSafetyCopilot(settings=load_settings())


def _save_uploaded_file(uploaded_file, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / uploaded_file.name
    dest.write_bytes(uploaded_file.getbuffer())
    return dest


def _load_json_if_exists(path: Path) -> dict | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def main() -> None:
    copilot = get_copilot()
    settings = copilot.settings

    st.title("🦺 Multimodal Industrial Safety Inspection Copilot")
    st.caption(
        "Computer Vision (YOLO) + Vision-Language Models (VLM) + RAG (FAISS) + LangChain Tool-Calling Agent"
    )
    st.warning(f"**Safety Governance Notice:** {settings.app.disclaimer}")

    with st.sidebar:
        st.header("Navigation & Runtime Settings")
        page = st.radio(
            "Workspace",
            [
                "Home Dashboard",
                "PPE Inspection (Image & Video)",
                "Visual Q&A (VLM + CV Fusion)",
                "Safety Manuals & Knowledge Base",
                "AI Agent & Safety Q&A",
                "Inspection Reports",
            ],
        )
        st.divider()
        conf_threshold = st.slider(
            "YOLO Confidence Threshold",
            min_value=0.10,
            max_value=0.90,
            value=float(settings.vision.confidence_threshold),
            step=0.05,
        )
        rag_top_k = st.slider("RAG Top-K Passages", min_value=1, max_value=8, value=int(settings.rag.top_k))
        rag_threshold = st.slider(
            "RAG Similarity Threshold",
            min_value=0.10,
            max_value=0.80,
            value=float(settings.rag.score_threshold),
            step=0.05,
        )
        rag_search_type = st.selectbox("RAG Search Strategy", ["similarity", "mmr"])

    status = copilot.get_system_status()

    # ------------------------------------------------------------------
    # PAGE 1: HOME DASHBOARD
    # ------------------------------------------------------------------
    if page == "Home Dashboard":
        st.subheader("System Health & Model Readiness")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Compute Device", status["device"].upper())
        c2.metric("YOLO Classes", status["yolo_classes"], "PPE Ready" if status["yolo_supports_core_ppe"] else "Base COCO")
        c3.metric("Indexed Manuals", status["indexed_documents"])
        c4.metric("Indexed Chunks", status["indexed_chunks"])

        with st.expander("Active Component Configuration", expanded=True):
            st.json(status)

        st.subheader("Dataset & Benchmark Evaluation Metrics")
        eval_dir = settings.resolve_path(settings.paths.eval_results_dir)
        yolo_eval = _load_json_if_exists(eval_dir / "yolo_test_metrics.json")
        rag_eval = _load_json_if_exists(eval_dir / "rag_eval_metrics.json")
        agent_eval = _load_json_if_exists(eval_dir / "agent_eval_metrics.json")
        sys_eval = _load_json_if_exists(eval_dir / "system_eval_metrics.json")

        ec1, ec2, ec3, ec4 = st.columns(4)
        if yolo_eval and "overall" in yolo_eval:
            ec1.metric("YOLO Test mAP@50", f"{yolo_eval['overall']['map50']:.3f}")
        else:
            ec1.metric("YOLO Test mAP@50", "Not run yet")

        if rag_eval and "summary" in rag_eval:
            ec2.metric("RAG Recall@K", f"{rag_eval['summary']['mean_recall_at_k']:.3f}")
        else:
            ec2.metric("RAG Recall@K", "Not run yet")

        if agent_eval and "summary" in agent_eval:
            ec3.metric("Agent Tool Accuracy", f"{agent_eval['summary']['tool_selection_accuracy']:.1%}")
        else:
            ec3.metric("Agent Tool Accuracy", "Not run yet")

        if sys_eval and "summary" in sys_eval:
            ec4.metric("Mean E2E Latency", f"{sys_eval['summary']['mean_total_latency_ms']:.0f} ms")
        else:
            ec4.metric("Mean E2E Latency", "Not run yet")

        eda_dir = settings.resolve_path(settings.paths.eda_dir)
        class_plot = eda_dir / "class_distribution.png"
        grid_plot = eda_dir / "sample_annotated_grid.png"
        if class_plot.exists() or grid_plot.exists():
            st.subheader("Dataset Exploratory Visualizations")
            p1, p2 = st.columns(2)
            if class_plot.exists():
                p1.image(str(class_plot), caption="Construction-PPE Split Class Distribution")
            if grid_plot.exists():
                p2.image(str(grid_plot), caption="Annotated Training Sample Grid")

    # ------------------------------------------------------------------
    # PAGE 2: PPE INSPECTION (IMAGE & VIDEO)
    # ------------------------------------------------------------------
    elif page == "PPE Inspection (Image & Video)":
        st.subheader("Upload Industrial Image or Video for PPE Detection")

        sample_dir = settings.resolve_path(settings.paths.sample_media_dir)
        sample_files = sorted(p for p in sample_dir.glob("*") if p.is_file()) if sample_dir.exists() else []

        col_up, col_sample = st.columns([2, 1])
        uploaded = col_up.file_uploader(
            "Upload Image or Video",
            type=["jpg", "jpeg", "png", "bmp", "webp", "mp4", "avi", "mov"],
        )
        selected_sample = col_sample.selectbox(
            "Or choose sample media",
            options=["None"] + [str(p) for p in sample_files],
        )

        media_path: Path | None = None
        if uploaded is not None:
            media_path = _save_uploaded_file(uploaded, settings.resolve_path(settings.paths.outputs_dir) / "uploads")
        elif selected_sample != "None":
            media_path = Path(selected_sample)

        if media_path is not None:
            st.session_state["active_media_path"] = str(media_path)
            if st.button("Run PPE Detection", type="primary"):
                with st.spinner("Running OpenCV + YOLO PPE detection..."):
                    cv_res = copilot.inspect_media(media_path, conf=conf_threshold)
                    st.session_state["last_cv_result"] = cv_res

        cv_res = st.session_state.get("last_cv_result")
        if cv_res is not None:
            comp = cv_res.compliance_summary
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Workers Predicted", comp.workers_detected)
            m2.metric("PPE Items Detected", sum(comp.ppe_items_detected.values()))
            m3.metric("Missing-PPE Candidates", sum(comp.missing_ppe_candidates.values()))
            m4.metric("Inference Latency", f"{cv_res.latency_ms:.1f} ms")

            if cv_res.media_type == "image":
                left, right = st.columns(2)
                left.image(cv_res.media_path, caption="Original Uploaded Image")
                if cv_res.annotated_media_path:
                    right.image(cv_res.annotated_media_path, caption="YOLO Annotated Predictions")
            else:
                st.info(
                    f"Analyzed {cv_res.sampled_frames} sampled keyframes from video "
                    f"({cv_res.width}x{cv_res.height}, {cv_res.fps} FPS)."
                )
                if cv_res.annotated_media_path and Path(cv_res.annotated_media_path).exists():
                    st.video(cv_res.annotated_media_path)
                annotated_dir = Path(cv_res.annotated_media_path).parent / "annotated_frames" if cv_res.annotated_media_path else None
                if annotated_dir and annotated_dir.exists():
                    frame_imgs = sorted(annotated_dir.glob("*.jpg"))[:6]
                    if frame_imgs:
                        st.image([str(p) for p in frame_imgs], caption=[p.name for p in frame_imgs], width=280)

            st.subheader("Advisory Compliance Notes (Human Verification Required)")
            for note in comp.advisory_notes:
                st.write(f"- {note}")

            if cv_res.detections:
                st.subheader("Detection Bounding Boxes & Confidence Scores")
                rows = [
                    {
                        "label": d.label,
                        "category": d.category,
                        "confidence": d.confidence,
                        "frame": d.frame_index,
                        "timestamp_sec": d.timestamp_sec,
                        "bbox": f"[{d.bbox.x1:.0f}, {d.bbox.y1:.0f}, {d.bbox.x2:.0f}, {d.bbox.y2:.0f}]",
                    }
                    for d in cv_res.detections
                ]
                st.dataframe(rows, width="stretch")

    # ------------------------------------------------------------------
    # PAGE 3: VISUAL Q&A (VLM + CV FUSION)
    # ------------------------------------------------------------------
    elif page == "Visual Q&A (VLM + CV Fusion)":
        st.subheader("Contextual Scene Understanding & Visual Q&A")
        active_media = st.session_state.get("active_media_path")
        uploaded_vlm = st.file_uploader(
            "Upload Image for Visual Q&A (or reuse active inspection media)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded_vlm is not None:
            active_media = str(
                _save_uploaded_file(uploaded_vlm, settings.resolve_path(settings.paths.outputs_dir) / "uploads")
            )
            st.session_state["active_media_path"] = active_media

        if active_media:
            st.info(f"Active visual target: `{active_media}`")
            if Path(active_media).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                st.image(active_media, caption="Selected Scene", width=460)
            question = st.text_input(
                "Ask a visual safety question about this scene",
                value="What tasks are workers performing, what PPE is visible, and what environmental hazards exist?",
            )
            if st.button("Analyze Scene with VLM + YOLO Fusion", type="primary"):
                with st.spinner("Running YOLO + VLM multimodal reasoning..."):
                    cv_res = copilot.inspect_media(active_media, conf=conf_threshold)
                    vlm_res = copilot.ask_visual_question(active_media, question=question, cv_result=cv_res)
                    st.session_state["last_cv_result"] = cv_res
                    st.session_state["last_vlm_result"] = vlm_res

            vlm_res = st.session_state.get("last_vlm_result")
            if vlm_res is not None:
                c1, c2 = st.columns(2)
                c1.markdown("### VLM Visual Summary (Model Observation)")
                c1.write(vlm_res.visual_summary)
                c2.markdown("### Visual Question Answer (Model Observation)")
                c2.write(vlm_res.vqa_answer)

                st.markdown("### Cross-Modal Fusion (Predictions Clearly Distinguished)")
                for item in vlm_res.fused_advisory_findings:
                    st.write(f"- {item}")
                st.caption(f"VLM: `{vlm_res.model_id}` | Latency: `{vlm_res.latency_ms:.1f} ms`")
        else:
            st.info("Upload an image above or select media in the PPE Inspection tab first.")

    # ------------------------------------------------------------------
    # PAGE 4: SAFETY MANUALS & KNOWLEDGE BASE
    # ------------------------------------------------------------------
    elif page == "Safety Manuals & Knowledge Base":
        st.subheader("Safety Manual Upload & FAISS Knowledge Base Management")
        manuals_dir = settings.resolve_path(settings.paths.manuals_dir)

        col_btn1, col_btn2 = st.columns(2)
        if col_btn1.button("Download Default OSHA Manuals & Rebuild Index", type="primary"):
            with st.spinner("Downloading OSHA manuals, chunking, and building FAISS embeddings..."):
                download_public_manuals(manuals_dir)
                manifest = copilot.rag_pipeline.ingest_manuals_directory(manuals_dir, download_defaults=True, rebuild=True)
                st.success(f"Indexed {manifest['total_chunks']} chunks across {len(manifest['sources'])} document(s).")

        if col_btn2.button("Rebuild Index from Existing Manuals Folder"):
            with st.spinner("Rebuilding FAISS index from local manuals..."):
                manifest = copilot.rag_pipeline.ingest_manuals_directory(manuals_dir, download_defaults=False, rebuild=True)
                st.success(f"Rebuilt index with {manifest['total_chunks']} chunks.")

        uploaded_docs = st.file_uploader(
            "Upload Additional Safety Manuals / SOPs (PDF, TXT, MD)",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded_docs and st.button("Ingest Uploaded Document(s)"):
            with st.spinner("Chunking and adding uploaded manuals to FAISS..."):
                for doc_file in uploaded_docs:
                    saved = _save_uploaded_file(doc_file, manuals_dir)
                    copilot.rag_pipeline.ingest_single_file(saved)
                st.success(f"Ingested {len(uploaded_docs)} document(s) into FAISS.")

        manifest = copilot.rag_pipeline.vector_store.get_manifest()
        st.markdown("### Indexed Documents Manifest")
        if manifest.get("sources"):
            rows = [
                {
                    "file": fname,
                    "title": meta.get("document_title", fname),
                    "chunks": meta.get("chunk_count", 0),
                    "pages_indexed": len(meta.get("pages", [])),
                }
                for fname, meta in manifest["sources"].items()
            ]
            st.dataframe(rows, width="stretch")
        else:
            st.info("No manuals indexed yet. Click 'Download Default OSHA Manuals & Rebuild Index' above.")

    # ------------------------------------------------------------------
    # PAGE 5: AI AGENT & SAFETY Q&A
    # ------------------------------------------------------------------
    elif page == "AI Agent & Safety Q&A":
        st.subheader("RAG Document Q&A & LangChain Multi-Tool Agent")
        tab_rag, tab_agent = st.tabs(["RAG Safety Manual Q&A", "Autonomous Tool-Calling Agent"])

        with tab_rag:
            rag_query = st.text_area(
                "Ask a safety compliance or OSHA procedure question",
                value="When are protective helmets and high-visibility warning garments required on industrial sites?",
            )
            if st.button("Query Safety Manuals (RAG)", type="primary"):
                with st.spinner("Retrieving relevant passages and generating grounded answer..."):
                    rag_res = copilot.query_safety_manuals(
                        rag_query,
                        top_k=rag_top_k,
                        score_threshold=rag_threshold,
                        search_type=rag_search_type,
                    )
                    st.session_state["last_rag_result"] = rag_res

            rag_res = st.session_state.get("last_rag_result")
            if rag_res is not None:
                if rag_res.abstained:
                    st.warning(f"Hallucination Guard Triggered: {rag_res.abstention_reason}")
                st.markdown("### Grounded Answer")
                st.write(rag_res.answer)
                st.caption(
                    f"Max Cosine Similarity: `{rag_res.max_score:.3f}` | Grounded: `{rag_res.is_grounded}` | Latency: `{rag_res.latency_ms:.1f} ms`"
                )
                st.markdown("### Retrieved Citations & Document Passages")
                for c in rag_res.citations:
                    with st.expander(f"{c.document_title} ({c.source_file}, p. {c.page_number}) — sim={c.score:.3f}"):
                        st.write(c.excerpt)

        with tab_agent:
            active_media = st.session_state.get("active_media_path")
            st.write(f"**Attached Media:** `{active_media or 'None (select in PPE Inspection tab)'}`")
            agent_prompt = st.text_area(
                "Give the AI Agent a multi-step inspection or research task",
                value=(
                    "Inspect the attached site image for PPE compliance, explain any visible hazards, "
                    "look up relevant OSHA PPE standards, and generate a formal inspection report."
                    if active_media
                    else "Retrieve OSHA guidance on head protection and eye protection for industrial workers."
                ),
            )
            if st.button("Execute LangChain Agent", type="primary"):
                with st.spinner("Agent selecting tools and executing multimodal workflow..."):
                    agent_res = copilot.run_agent(agent_prompt, media_path=active_media)
                    st.session_state["last_agent_result"] = agent_res

            agent_res = st.session_state.get("last_agent_result")
            if agent_res is not None:
                st.markdown("### Agent Final Response")
                if agent_res.success:
                    st.write(agent_res.final_answer)
                else:
                    st.error(agent_res.final_answer)

                st.markdown("### Tool Invocation Trace")
                if agent_res.tool_traces:
                    st.dataframe(
                        [
                            {
                                "tool": t.tool_name,
                                "status": t.status,
                                "latency_ms": t.latency_ms,
                                "arguments": json.dumps(t.arguments),
                            }
                            for t in agent_res.tool_traces
                        ],
                        width="stretch",
                    )
                else:
                    st.info("No external tools were invoked by the agent for this query.")

                if agent_res.inspection_report is not None:
                    st.session_state["last_report"] = agent_res.inspection_report
                    st.success(f"Generated Inspection Report `{agent_res.inspection_report.report_id}` (view in Inspection Reports tab).")

    # ------------------------------------------------------------------
    # PAGE 6: INSPECTION REPORTS
    # ------------------------------------------------------------------
    elif page == "Inspection Reports":
        st.subheader("Evidence-Based Safety Inspection Report Generator")
        active_media = st.session_state.get("active_media_path")
        focus = st.text_input(
            "Inspection Focus",
            value="Evaluate worker PPE compliance, proximity to equipment, and OSHA safety requirements.",
        )
        include_vlm = st.checkbox("Include VLM Scene Understanding (slower on CPU/MPS)", value=True)

        if active_media and st.button("Generate Full Multimodal Inspection Report", type="primary"):
            with st.spinner("Running full CV + VLM + RAG inspection pipeline..."):
                out = copilot.run_full_inspection(
                    media_path=active_media,
                    inspector_question=focus,
                    run_vlm=include_vlm,
                    conf=conf_threshold,
                )
                st.session_state["last_cv_result"] = out["cv_result"]
                st.session_state["last_vlm_result"] = out["vlm_result"]
                st.session_state["last_rag_result"] = out["rag_result"]
                st.session_state["last_report"] = out["report"]

        report = st.session_state.get("last_report")
        if report is not None:
            md_text = report.to_markdown()
            st.markdown(md_text)
            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Download Report (Markdown)",
                data=md_text,
                file_name=f"{report.report_id}.md",
                mime="text/markdown",
            )
            dl2.download_button(
                "Download Report (JSON)",
                data=report.model_dump_json(indent=2),
                file_name=f"{report.report_id}.json",
                mime="application/json",
            )
        else:
            st.info("Upload media and run an inspection or agent report to view and export the report here.")


if __name__ == "__main__":
    main()
