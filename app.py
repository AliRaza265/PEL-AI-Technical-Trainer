from pathlib import Path
import streamlit as st
import main

st.set_page_config(
    page_title="PEL AI Technical Trainer",
    page_icon="🔧",
    layout="wide",
)


main.init_memory_db()

def _ensure_product_session(product: str) -> str:
    """Return an active SQLite session_id for the selected product."""
    key = f"active_session_{product}"
    if key not in st.session_state:
        existing = main.list_chat_sessions(product=product)
        if existing:
            st.session_state[key] = existing[0]["session_id"]
        else:
            st.session_state[key] = main.create_chat_session(product=product)
    return st.session_state[key]


def _check_api_key_ready() -> bool:
    """Check whether GOOGLE_API_KEY is configured without exposing the key."""
    try:
        main.get_google_api_key()
        return True
    except ValueError:
        return False


with st.sidebar:
    st.title("🔧 PEL AI Trainer")
    st.caption("Official PEL Technical Support & Training Assistant")

    selected_product = st.selectbox(
        "Product",
        options=list(main.PRODUCTS),
        index=0,
    )
    selected_role = st.selectbox(
        "User Role",
        options=list(main.USER_ROLES),
        index=0,
    )
    selected_language = st.radio(
        "Response Language",
        options=list(main.LANGUAGES),
        horizontal=True,
    )
    auto_urdu_video = st.checkbox(
        "🎬 Auto-generate Urdu Video per Answer",
        value=True,
    )

    st.divider()
    st.subheader("💬 Conversation Sessions")

    active_session_id = _ensure_product_session(selected_product)
    product_sessions = main.list_chat_sessions(product=selected_product)

    if st.button("➕ New Session", use_container_width=True):
        new_id = main.create_chat_session(product=selected_product)
        st.session_state[f"active_session_{selected_product}"] = new_id
        st.rerun()

    if product_sessions:
        session_ids = [s["session_id"] for s in product_sessions]
        if active_session_id not in session_ids:
            active_session_id = session_ids[0]
            st.session_state[f"active_session_{selected_product}"] = active_session_id

        session_labels = {
            s["session_id"]: f"{s['title']} ({s['message_count']} msgs)"
            for s in product_sessions
        }
        chosen_session = st.selectbox(
            "Saved Sessions",
            options=session_ids,
            index=session_ids.index(active_session_id),
            format_func=lambda sid: session_labels.get(sid, sid),
        )
        if chosen_session != active_session_id:
            st.session_state[f"active_session_{selected_product}"] = chosen_session
            active_session_id = chosen_session
            st.rerun()

    col_clear, col_del = st.columns(2)
    with col_clear:
        if st.button("🧹 Clear Chat", use_container_width=True):
            main.clear_session_history(active_session_id)
            st.rerun()
    with col_del:
        if st.button("🗑️ Delete", use_container_width=True):
            main.delete_chat_session(active_session_id)
            st.session_state.pop(f"active_session_{selected_product}", None)
            st.rerun()

    st.divider()
    st.subheader("📚 PDF Knowledge Library")
    pdfs = main.list_product_pdfs(selected_product)
    index_ready = main.faiss_index_exists(selected_product)
    st.caption(
        f"PDFs: {len(pdfs)} | FAISS Index: {'✅ Ready' if index_ready else '⚠️ Not Built'}"
    )
    for pdf in pdfs:
        st.caption(f"• {pdf['name']} ({pdf['size_kb']} KB)")

    uploaded_pdfs = st.file_uploader(
        "Upload Training PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_up_{selected_product}",
    )
    if uploaded_pdfs and st.button("📥 Save & Rebuild Index", use_container_width=True):
        with st.spinner("Saving PDFs and rebuilding FAISS index..."):
            for up in uploaded_pdfs:
                main.save_uploaded_pdf(selected_product, up.name, up.getvalue())
            build_res = main.build_product_faiss_index(selected_product)
        if build_res["ok"]:
            st.success(
                f"Indexed {build_res['pages_count']} pages ({build_res['chunks_count']} chunks)."
            )
            st.rerun()
        else:
            st.error(str(build_res["error"]))

    if st.button("🔄 Rebuild FAISS Index", use_container_width=True):
        with st.spinner(f"Building FAISS index for {selected_product}..."):
            build_res = main.build_product_faiss_index(selected_product)
        if build_res["ok"]:
            st.success(
                f"Index built: {build_res['pages_count']} pages, {build_res['chunks_count']} chunks."
            )
        else:
            st.error(str(build_res["error"]))


st.header(f"PEL AI Technical Trainer — {selected_product}")
st.caption(
    f"Role: **{selected_role}** | Language: **{selected_language}** | "
    f"Session: `{active_session_id}`"
)

if not _check_api_key_ready():
    st.warning(
        "GOOGLE_API_KEY is not set in `.env`. Add your Gemini API key in `.env` "
        "and restart/rerun to enable AI responses and Gemini Vision image analysis."
    )

tab_chat, tab_image, tab_audio = st.tabs(
    ["💬 Technical Assistant Chat", "🖼️ Image Analysis", "🎙️ Audio Transcription"]
)


with tab_chat:
    active_image_path = st.session_state.get(f"attached_image_{selected_product}")
    if active_image_path and Path(active_image_path).exists():
        img_col, btn_col = st.columns([4, 1])
        with img_col:
            st.info(f"Attached image for agent inspection: **{Path(active_image_path).name}**")
        with btn_col:
            if st.button("Remove Image"):
                st.session_state.pop(f"attached_image_{selected_product}", None)
                st.rerun()

    history_rows = main.get_session_messages(active_session_id)
    if not history_rows:
        st.info(
            f"Ask any {selected_product} question in English or Urdu "
            "(installation, operation, maintenance, troubleshooting, or safety)."
        )

    for row in history_rows:
        with st.chat_message(row["role"]):
            st.markdown(row["content"])
            v_path = row.get("video_path") or ""
            if v_path and Path(v_path).exists():
                st.video(v_path)
                with open(v_path, "rb") as vf:
                    st.download_button(
                        "⬇️ Download Urdu Video",
                        data=vf.read(),
                        file_name=Path(v_path).name,
                        mime="video/mp4",
                        key=f"dl_vid_{row['id']}",
                    )
            meta_parts = []
            if row.get("image_name"):
                meta_parts.append(f"Image: {row['image_name']}")
            if row.get("tools_used"):
                meta_parts.append("Tools: " + ", ".join(row["tools_used"]))
            if meta_parts:
                st.caption(" | ".join(meta_parts))

    prefill_voice_text = st.session_state.pop("voice_transcript_ready", "")
    user_prompt = st.chat_input(
        f"Ask about PEL {selected_product} ({selected_language})..."
    )
    if not user_prompt and prefill_voice_text:
        user_prompt = prefill_voice_text

    if user_prompt:
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            spinner_msg = (
                "Searching PEL docs & generating Urdu video explanation..."
                if auto_urdu_video
                else "Searching official PEL documentation and thinking..."
            )
            with st.spinner(spinner_msg):
                response = main.ask_pel_trainer(
                    session_id=active_session_id,
                    product=selected_product,
                    query=user_prompt,
                    user_role=selected_role,
                    language=selected_language,
                    active_image_path=active_image_path,
                    generate_video=auto_urdu_video,
                )
            if response["ok"]:
                st.markdown(response["answer"])
                if response.get("video_path") and Path(str(response["video_path"])).exists():
                    st.video(str(response["video_path"]))
                elif response.get("video_error"):
                    st.warning(str(response["video_error"]))
                if response.get("tools_used"):
                    st.caption("Tools: " + ", ".join(response["tools_used"]))
                st.rerun()
            else:
                st.error(str(response["answer"]))

with tab_image:
    st.subheader(f"{selected_product} Visual Inspection")
    st.caption(
        "Upload a photo or select a training diagram. Visual observations are "
        "separated from confirmed internal faults, with safety guidance included."
    )

    uploaded_img = st.file_uploader(
        "Upload Product Image",
        type=["png", "jpg", "jpeg", "jfif", "webp"],
        key=f"img_up_{selected_product}",
    )

    sample_images = main.list_product_images(selected_product)
    sample_names = ["(None)"] + [img["name"] for img in sample_images]
    chosen_sample = st.selectbox(
        "Or choose an existing product image/diagram",
        options=sample_names,
        key=f"sample_img_{selected_product}",
    )

    target_image_path = None
    if uploaded_img is not None:
        upload_sig = f"{selected_product}:{uploaded_img.name}:{uploaded_img.size}"
        if st.session_state.get("last_uploaded_img_sig") != upload_sig:
            saved_path = main.save_uploaded_image(
                selected_product, uploaded_img.name, uploaded_img.getvalue()
            )
            st.session_state["last_uploaded_img_sig"] = upload_sig
            st.session_state["last_uploaded_img_path"] = str(saved_path)
        target_image_path = st.session_state.get("last_uploaded_img_path")
    elif chosen_sample != "(None)":
        for img in sample_images:
            if img["name"] == chosen_sample:
                target_image_path = img["path"]
                break

    if target_image_path and Path(target_image_path).exists():
        col_preview, col_ctrl = st.columns([1, 1])
        with col_preview:
            st.image(target_image_path, caption=Path(target_image_path).name, use_container_width=True)
        with col_ctrl:
            visual_question = st.text_area(
                "What would you like to inspect?",
                value="Identify visible components, any external issues, and safety warnings.",
                key=f"vis_q_{selected_product}",
            )
            if st.button("🔍 Analyze Image with Gemini Vision", use_container_width=True):
                with st.spinner("Analyzing image..."):
                    analysis = main.analyze_product_image(
                        product=selected_product,
                        image_path=target_image_path,
                        question=visual_question,
                        language=selected_language,
                    )
                st.session_state[f"last_img_analysis_{selected_product}"] = analysis

            if st.button("📎 Attach Image to Chat Session", use_container_width=True):
                st.session_state[f"attached_image_{selected_product}"] = target_image_path
                st.success("Image attached! Switch to the Chat tab to ask questions about it.")

        last_analysis = st.session_state.get(f"last_img_analysis_{selected_product}")
        if last_analysis:
            st.markdown("### Visual Analysis Result")
            st.markdown(last_analysis)


with tab_audio:
    st.subheader("Voice Question Transcription (Hugging Face Whisper)")
    w_status = main.get_whisper_status()
    if w_status["hf_token_set"]:
        st.success(
            f"Hugging Face API Token connected | Whisper Ready (`{w_status['model']}`)"
        )
    else:
        st.info(
            f"Whisper Ready (`{w_status['model']}`). Add `HUGGINGFACEHUB_API_TOKEN` in `.env` "
            "for authenticated Hugging Face Hub & Inference API access."
        )

    col_rec, col_up = st.columns(2)
    with col_rec:
        recorded_audio = st.audio_input(
            "Record Voice Question (Mic)",
            key=f"audio_rec_{selected_product}",
        )
    with col_up:
        audio_file = st.file_uploader(
            "Or Upload Audio File",
            type=["wav", "mp3", "m4a", "ogg", "webm"],
            key=f"audio_up_{selected_product}",
        )

    active_audio = recorded_audio if recorded_audio is not None else audio_file
    if active_audio is not None:
        audio_bytes = active_audio.getvalue()
        audio_name = getattr(active_audio, "name", "recorded_voice.wav")
        st.audio(audio_bytes)
        if st.button("📝 Transcribe Audio with Whisper", use_container_width=True):
            with st.spinner("Transcribing audio via Hugging Face Whisper..."):
                res = main.transcribe_audio_bytes(
                    audio_bytes=audio_bytes,
                    filename=audio_name,
                    language_hint=selected_language,
                )
            if res["ok"]:
                st.session_state["last_transcript"] = res["text"]
                st.session_state["last_transcript_engine"] = res.get("engine", "")
                st.success(f"Transcription complete ({res.get('engine', 'Whisper')})!")
            else:
                st.warning(str(res["error"]))

    transcript_text = st.session_state.get("last_transcript", "")
    if transcript_text:
        if st.session_state.get("last_transcript_engine"):
            st.caption(f"Engine: {st.session_state['last_transcript_engine']}")
        edited_transcript = st.text_area("Transcribed Question", value=transcript_text)
        if st.button("➡️ Send Transcript to Chat", use_container_width=True):
            st.session_state["voice_transcript_ready"] = edited_transcript
            st.success("Transcript queued! Open the Technical Assistant Chat tab to see the response.")
