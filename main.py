import asyncio
import base64
from contextlib import closing
from io import BytesIO
import json
import mimetypes
import os
import re
import sqlite3
import subprocess
import textwrap
from concurrent.futures import ThreadPoolExecutor
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional
import edge_tts
import imageio_ffmpeg
import numpy as np
from dotenv import load_dotenv
from gtts import gTTS
from huggingface_hub import InferenceClient
from moviepy import AudioFileClip, ImageClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont
from transformers import pipeline as hf_pipeline
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "pel_trainer_memory.db"

PRODUCTS = ("Air Conditioner", "Refrigerator", "Microwave Oven")
PRODUCT_DIRS = {
    "Air Conditioner": "Air_Conditioner",
    "Refrigerator": "Refrigerator",
    "Microwave Oven": "Microwave_Oven",
}
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
WHISPER_MODEL_NAME = os.getenv("HF_WHISPER_MODEL", "openai/whisper-tiny")
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def get_hf_api_token() -> str:
    """Return the Hugging Face API token from .env and sync HF_TOKEN env var."""
    load_dotenv(override=False)
    token = (
        os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_API_KEY")
        or ""
    ).strip()
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = token
    return token

get_hf_api_token()


def get_google_api_key() -> str:
    """Return the Gemini API key from environment variables or raise a clear error."""
    load_dotenv(override=False)
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Please set GOOGLE_API_KEY in your .env file."
        )
    return api_key


@lru_cache(maxsize=1)
def init_embeddings() -> HuggingFaceEmbeddings:
    """Initialize CPU-friendly Hugging Face sentence-transformer embeddings."""
    return HuggingFaceEmbeddings(
        model=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def init_gemini_llm(
    model_name: Optional[str] = None,
    temperature: float = 0.2,
) -> ChatGoogleGenerativeAI:
    """Initialize the Gemini chat model via LangChain."""
    api_key = get_google_api_key()
    selected_model = (model_name or DEFAULT_GEMINI_MODEL).strip()
    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=api_key,
        temperature=temperature,
    )


def test_initializations() -> dict:
    """Verify Hugging Face embeddings and Gemini LLM initialization."""
    results = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_ok": False,
        "embedding_dim": 0,
        "gemini_model": DEFAULT_GEMINI_MODEL,
        "gemini_ok": False,
        "gemini_error": None,
    }
    embeddings = init_embeddings()
    sample_vec = embeddings.embed_query("PEL Air Conditioner inverter test")
    results["embedding_ok"] = len(sample_vec) > 0
    results["embedding_dim"] = len(sample_vec)

    try:
        llm = init_gemini_llm()
        results["gemini_client_ready"] = llm is not None
        response = llm.invoke("Reply with exactly: PEL_GEMINI_OK")
        results["gemini_ok"] = "PEL_GEMINI_OK" in str(response.content)
        results["gemini_response"] = str(response.content).strip()
    except Exception as exc:
        results["gemini_error"] = str(exc)

    return results

def validate_product(product: str) -> str:
    """Validate that the selected product is within the allowed PEL scope."""
    if product not in PRODUCT_DIRS:
        allowed = ", ".join(PRODUCTS)
        raise ValueError(
            f"Unsupported product '{product}'. Allowed products are: {allowed}."
        )
    return product


def get_product_paths(product: str) -> Dict[str, Path]:
    """Return directory paths for documents, images, videos, and FAISS index."""
    validate_product(product)
    product_root = DATA_DIR / PRODUCT_DIRS[product]
    paths = {
        "root": product_root,
        "documents": product_root / "documents",
        "images": product_root / "images",
        "videos": product_root / "videos",
        "faiss_index": product_root / "faiss_index",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def list_product_pdfs(product: str) -> List[Dict[str, object]]:
    """List official and uploaded PDFs for the selected product."""
    docs_dir = get_product_paths(product)["documents"]
    pdf_files = sorted(docs_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    return [
        {
            "name": pdf.name,
            "path": str(pdf),
            "size_kb": round(pdf.stat().st_size / 1024, 1),
        }
        for pdf in pdf_files
    ]


def save_uploaded_pdf(product: str, filename: str, file_bytes: bytes) -> Path:
    """Save a PDF file into the selected product's documents directory."""
    safe_name = Path(filename).name
    if not safe_name.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported in the knowledge library.")
    docs_dir = get_product_paths(product)["documents"]
    target_path = docs_dir / safe_name
    target_path.write_bytes(file_bytes)
    return target_path


def clean_pdf_text(text: str) -> str:
    """Clean extracted PDF text while preserving all technical details."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\ufeff]", "", cleaned)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def load_product_documents(product: str) -> List[Document]:
    """Load and clean all PDF documents for a single product using PyMuPDFLoader."""
    docs_dir = get_product_paths(product)["documents"]
    pdf_files = sorted(docs_dir.glob("*.pdf"), key=lambda p: p.name.lower())
    if not pdf_files:
        return []

    loaded_docs: List[Document] = []
    for pdf_path in pdf_files:
        loader = PyMuPDFLoader(str(pdf_path))
        pages = loader.load()
        for doc in pages:
            cleaned_text = clean_pdf_text(doc.page_content)
            if not cleaned_text:
                continue
            page_idx = int(doc.metadata.get("page", 0))
            doc.page_content = cleaned_text
            doc.metadata["product"] = product
            doc.metadata["document_name"] = pdf_path.name
            doc.metadata["page_number"] = page_idx + 1
            loaded_docs.append(doc)

    return loaded_docs


def split_documents(
    documents: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> List[Document]:
    """Split cleaned PDF pages into overlapping chunks for semantic search."""
    if not documents:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def faiss_index_exists(product: str) -> bool:
    """Check whether a saved FAISS index exists for the selected product."""
    index_dir = get_product_paths(product)["faiss_index"]
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()


def build_product_faiss_index(product: str) -> Dict[str, object]:
    """Extract PDFs, create chunks, embed with Hugging Face, and save FAISS index."""
    validate_product(product)
    paths = get_product_paths(product)
    pdfs = list_product_pdfs(product)
    if not pdfs:
        return {
            "ok": False,
            "product": product,
            "documents_count": 0,
            "pages_count": 0,
            "chunks_count": 0,
            "index_path": str(paths["faiss_index"]),
            "error": f"No PDF documents found in {paths['documents']}.",
        }

    pages = load_product_documents(product)
    if not pages:
        return {
            "ok": False,
            "product": product,
            "documents_count": len(pdfs),
            "pages_count": 0,
            "chunks_count": 0,
            "index_path": str(paths["faiss_index"]),
            "error": "PDF files exist but no readable text could be extracted.",
        }

    chunks = split_documents(pages)
    embeddings = init_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(paths["faiss_index"]))

    return {
        "ok": True,
        "product": product,
        "documents_count": len(pdfs),
        "pages_count": len(pages),
        "chunks_count": len(chunks),
        "index_path": str(paths["faiss_index"]),
        "error": None,
    }


def load_product_faiss_index(product: str) -> FAISS:
    """Load the FAISS vector index for the selected product only."""
    validate_product(product)
    index_dir = get_product_paths(product)["faiss_index"]
    if not faiss_index_exists(product):
        raise FileNotFoundError(
            f"FAISS index not found for '{product}'. Please build the index first."
        )
    embeddings = init_embeddings()
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve_product_context(
    product: str,
    query: str,
    k: int = 4,
) -> List[Dict[str, object]]:
    """Retrieve the top-k relevant chunks from the selected product's FAISS index."""
    validate_product(product)
    if not query or not query.strip():
        return []

    if not faiss_index_exists(product):
        build_result = build_product_faiss_index(product)
        if not build_result["ok"]:
            raise FileNotFoundError(str(build_result["error"]))

    vector_store = load_product_faiss_index(product)
    results_with_scores = vector_store.similarity_search_with_score(query.strip(), k=k)
    formatted: List[Dict[str, object]] = []
    for doc, score in results_with_scores:
        formatted.append(
            {
                "product": doc.metadata.get("product", product),
                "document_name": doc.metadata.get("document_name", "Unknown PDF"),
                "page_number": doc.metadata.get("page_number", "N/A"),
                "score": round(float(score), 4),
                "content": doc.page_content,
            }
        )
    return formatted


def test_rag_pipeline() -> Dict[str, object]:
    """Build FAISS indexes for all three products and test semantic retrieval."""
    sample_queries = {
        "Air Conditioner": "AC not cooling troubleshooting and air filter cleaning",
        "Refrigerator": "Refrigerator compressor and cooling system",
        "Microwave Oven": "Microwave oven high voltage safety and magnetron",
    }
    report: Dict[str, object] = {}
    for product in PRODUCTS:
        build_info = build_product_faiss_index(product)
        hits = []
        if build_info["ok"]:
            hits = retrieve_product_context(product, sample_queries[product], k=2)
        report[product] = {
            "build": build_info,
            "sample_hits": [
                {
                    "document_name": h["document_name"],
                    "page_number": h["page_number"],
                    "score": h["score"],
                    "preview": str(h["content"])[:140],
                }
                for h in hits
            ],
        }
    return report


USER_ROLES = (
    "Field Technician",
    "Customer Care Agent",
    "Authorized Service Partner",
    "PEL Employee",
)
LANGUAGES = ("English", "Urdu")


def _format_retrieved_chunks(product: str, chunks: List[Dict[str, object]]) -> str:
    """Format retrieved FAISS chunks with document names and page numbers."""
    if not chunks:
        return (
            f"No relevant information found in the official PEL knowledge library "
            f"for {product}."
        )
    sections = []
    for idx, item in enumerate(chunks, start=1):
        sections.append(
            f"[Result {idx}] Source: {item['document_name']} | "
            f"Page: {item['page_number']}\n{item['content']}"
        )
    return "\n\n---\n\n".join(sections)


def extract_message_text(message: BaseMessage) -> str:
    """Safely extract plain text from a LangChain message across content formats."""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


def list_product_images(product: str) -> List[Dict[str, object]]:
    """List saved reference or uploaded images for the selected product."""
    images_dir = get_product_paths(product)["images"]
    exts = {".png", ".jpg", ".jpeg", ".jfif", ".webp", ".bmp"}
    files = sorted(
        (p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts),
        key=lambda p: p.name.lower(),
    )
    return [
        {"name": p.name, "path": str(p), "size_kb": round(p.stat().st_size / 1024, 1)}
        for p in files
    ]


def save_uploaded_image(product: str, filename: str, file_bytes: bytes) -> Path:
    """Save an uploaded product image into the selected product's images directory."""
    safe_name = Path(filename).name
    images_dir = get_product_paths(product)["images"]
    target_path = images_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    target_path.write_bytes(file_bytes)
    return target_path


def _encode_image_as_data_uri(image_path: str) -> str:
    """Open an image (including .jfif) with Pillow and return a base64 JPEG data URI."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    with Image.open(path) as img:
        rgb_img = img.convert("RGB")
        buffer = BytesIO()
        rgb_img.save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


def analyze_product_image(
    product: str,
    image_path: str,
    question: str = "Identify visible components, potential issues, and safety warnings.",
    language: str = "English",
) -> str:
    """Analyze a product image using Gemini Vision with strict product and safety rules."""
    validate_product(product)
    if not image_path or not Path(image_path).exists():
        return "No valid image file was provided for visual analysis."

    try:
        data_uri = _encode_image_as_data_uri(image_path)
    except Exception as exc:
        return f"Unable to read the uploaded image '{Path(image_path).name}': {exc}"

    prompt_text = (
        f"You are the PEL AI Technical Trainer analyzing an image for: {product}.\n"
        f"Respond in {language} using simple, technician-friendly language.\n"
        f"User question: {question.strip() or 'Inspect this product image.'}\n\n"
        "Follow these rules strictly:\n"
        "1. Section 1 — Visual Observations: Describe ONLY components, labels, wiring, "
        "damage, frost/ice, burn marks, or physical conditions directly visible in the image.\n"
        "2. Section 2 — Possible Technical Context & Limitations: Explain what the visible "
        "parts do for this PEL product, and explicitly state what CANNOT be confirmed visually "
        "(do NOT claim an image confirms an internal electrical or mechanical fault).\n"
        "3. Section 3 — Safety Warnings & Next Steps: Include clear safety warnings (never "
        "touch live electrical parts, never open microwave ovens or touch high-voltage parts, "
        "and recommend a qualified technician for internal inspection)."
    )

    try:
        llm = init_gemini_llm(temperature=0.2)
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]
        )
        response = llm.invoke([message])
        return extract_message_text(response) or "No visual analysis returned by Gemini."
    except Exception as exc:
        return f"Gemini Vision image analysis failed: {exc}"


@lru_cache(maxsize=1)
def init_whisper_pipeline():
    """Load the local Hugging Face Whisper ASR pipeline using the configured HF token."""
    get_hf_api_token()
    return hf_pipeline(
        "automatic-speech-recognition",
        model=WHISPER_MODEL_NAME,
        device="cpu",
    )


def get_whisper_status() -> Dict[str, object]:
    """Return Whisper availability and Hugging Face authentication status."""
    hf_token_set = bool(get_hf_api_token())
    return {
        "available": True,
        "hf_token_set": hf_token_set,
        "model": WHISPER_MODEL_NAME,
    }


def is_whisper_available() -> bool:
    """Check whether Hugging Face Whisper ASR or local openai-whisper is available."""
    return bool(get_whisper_status()["available"])


def _decode_audio_to_16k_mono(audio_path: Path) -> np.ndarray:
    """Decode any audio format (wav/mp3/m4a/ogg/webm) to 16kHz float32 PCM via imageio-ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(audio_path),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    language_hint: Optional[str] = None,
) -> Dict[str, object]:
    """Transcribe uploaded or recorded audio using Hugging Face Whisper (API or local transformers)."""
    if not audio_bytes:
        return {"ok": False, "text": "", "engine": "", "error": "Empty audio input."}

    hf_token = get_hf_api_token()
    suffix = Path(filename).suffix or ".wav"
    temp_path = BASE_DIR / f"_tmp_{uuid.uuid4().hex[:8]}{suffix}"

    try:
        temp_path.write_bytes(audio_bytes)
        if hf_token:
            try:
                client = InferenceClient(token=hf_token)
                api_res = client.automatic_speech_recognition(
                    str(temp_path),
                    model="openai/whisper-large-v3-turbo",
                )
                api_text = str(getattr(api_res, "text", "") or "").strip()
                if api_text:
                    return {
                        "ok": True,
                        "text": api_text,
                        "engine": "HF Inference API (whisper-large-v3-turbo)",
                        "error": None,
                    }
            except Exception:
                pass

        audio_array = _decode_audio_to_16k_mono(temp_path)
        asr = init_whisper_pipeline()
        gen_kwargs = {"task": "transcribe"}
        if language_hint == "Urdu":
            gen_kwargs["language"] = "urdu"
        elif language_hint == "English":
            gen_kwargs["language"] = "english"

        result = asr(
            {"sampling_rate": 16000, "raw": audio_array},
            generate_kwargs=gen_kwargs,
        )
        text = str(result.get("text", "")).strip()
        return {
            "ok": bool(text),
            "text": text,
            "engine": f"Hugging Face Whisper ({WHISPER_MODEL_NAME})",
            "error": None if text else "No speech detected in the audio.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "text": "",
            "engine": "",
            "error": f"Audio transcription failed: {exc}",
        }
    finally:
        temp_path.unlink(missing_ok=True)


def create_product_tools(
    product: str,
    language: str = "English",
    active_image_path: Optional[str] = None,
) -> List[object]:
    """Create the four product-scoped LangChain tools for the selected product."""
    validate_product(product)

    @tool
    def product_knowledge_search(query: str) -> str:
        """Search the selected PEL product's FAISS vector index and return relevant PDF excerpts with document name and page number."""
        try:
            chunks = retrieve_product_context(product, query, k=4)
            return _format_retrieved_chunks(product, chunks)
        except Exception as exc:
            return f"Knowledge search error for {product}: {exc}"

    @tool
    def product_information(topic: str) -> str:
        """Retrieve product-specific overview, specifications, installation, operation, or maintenance information from the selected product's PDF library."""
        try:
            pdfs = list_product_pdfs(product)
            pdf_names = ", ".join(p["name"] for p in pdfs) if pdfs else "None"
            chunks = retrieve_product_context(
                product,
                f"{product} {topic} overview operation installation maintenance",
                k=4,
            )
            header = f"Selected Product: {product}\nAvailable Documents: {pdf_names}\n\n"
            return header + _format_retrieved_chunks(product, chunks)
        except Exception as exc:
            return f"Product information retrieval error for {product}: {exc}"

    @tool
    def technical_troubleshooting(issue_description: str) -> str:
        """Retrieve official PEL troubleshooting steps, possible causes, and recommended actions for a reported problem without inventing error codes or specs."""
        try:
            chunks = retrieve_product_context(
                product,
                f"troubleshooting problem possible cause recommended action {issue_description}",
                k=5,
            )
            body = _format_retrieved_chunks(product, chunks)
            note = (
                "\n\nReminder: Only report causes, error codes, and actions confirmed "
                "in the retrieved PEL documentation. Direct high-voltage or live "
                "electrical repairs to qualified technicians."
            )
            return body + note
        except Exception as exc:
            return f"Troubleshooting retrieval error for {product}: {exc}"

    @tool
    def image_analysis(visual_question: str, image_path: str = "") -> str:
        """Analyze an uploaded product image using Gemini Vision to identify visible components or external issues while separating visual observations from confirmed technical faults."""
        target_path = (image_path or active_image_path or "").strip()
        if not target_path:
            return (
                "No product image is currently uploaded. Ask the user to upload an "
                "image if visual inspection is needed."
            )
        try:
            return analyze_product_image(
                product=product,
                image_path=target_path,
                question=visual_question,
                language=language,
            )
        except Exception as exc:
            return f"Image analysis error for {product}: {exc}"

    return [
        product_knowledge_search,
        product_information,
        technical_troubleshooting,
        image_analysis,
    ]


def build_agent_system_prompt(product: str, user_role: str, language: str) -> str:
    """Build the system prompt enforcing grounding, language, product scope, and safety."""
    validate_product(product)
    return (
        f"You are the official PEL AI Technical Trainer assisting a {user_role}.\n"
        f"Selected Product: {product}\n"
        f"Required Response Language: {language}\n\n"
        "Strict Rules:\n"
        f"1. Focus ONLY on {product}. Never mix information from other appliances.\n"
        "2. Always call the available tools to check official PEL documentation before "
        "answering technical, installation, operation, maintenance, or troubleshooting questions.\n"
        "3. Understand both English and Urdu questions, and ALWAYS write your final response "
        f"in {language} using simple, technician-friendly wording.\n"
        "4. Prefer official PEL documentation over general knowledge. Cite the exact "
        "document name and page number from tool outputs whenever available.\n"
        "5. If the official PEL knowledge library does not contain the answer, clearly state "
        "that the information is not available in the loaded PEL documents.\n"
        "6. NEVER invent product specifications, warranty policies, error codes, or repair procedures.\n"
        "7. Safety First:\n"
        "   - NEVER instruct users to touch live electrical components.\n"
        "   - NEVER instruct users to open microwave ovens or handle high-voltage components.\n"
        "   - Direct dangerous or internal electrical/refrigerant repairs to qualified technicians.\n"
        "8. When discussing an uploaded image, clearly separate what is visually observed from "
        "what is technically confirmed, and never claim an image confirms an internal electrical "
        "or mechanical fault."
    )


def create_pel_agent(
    product: str,
    user_role: str = "Field Technician",
    language: str = "English",
    active_image_path: Optional[str] = None,
    model_name: Optional[str] = None,
):
    """Create a LangChain agent equipped with product-scoped tools and Gemini LLM."""
    llm = init_gemini_llm(model_name=model_name, temperature=0.2)
    tools = create_product_tools(
        product=product,
        language=language,
        active_image_path=active_image_path,
    )
    system_prompt = build_agent_system_prompt(product, user_role, language)
    return create_agent(model=llm, tools=tools, system_prompt=system_prompt)


def run_agent_query(
    product: str,
    query: str,
    user_role: str = "Field Technician",
    language: str = "English",
    chat_history: Optional[List[BaseMessage]] = None,
    active_image_path: Optional[str] = None,
) -> Dict[str, object]:
    """Run a user query through the LangChain agent and return response and tool trace."""
    validate_product(product)
    if not query or not query.strip():
        return {"ok": False, "answer": "Please enter a question.", "tools_used": [], "error": "Empty query"}

    try:
        agent = create_pel_agent(
            product=product,
            user_role=user_role,
            language=language,
            active_image_path=active_image_path,
        )
        messages: List[BaseMessage] = list(chat_history or [])
        user_text = query.strip()
        if active_image_path:
            user_text += f"\n[Uploaded image available for inspection: {Path(active_image_path).name}]"
        messages.append(HumanMessage(content=user_text))

        result = agent.invoke({"messages": messages})
        out_messages = result.get("messages", [])
        tools_used = []
        for msg in out_messages:
            tool_calls = getattr(msg, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    name = tc.get("name") if isinstance(tc, dict) else getattr(tc, "name", None)
                    if name and name not in tools_used:
                        tools_used.append(name)

        final_msg = out_messages[-1] if out_messages else AIMessage(content="")
        answer = extract_message_text(final_msg)
        return {
            "ok": True,
            "answer": answer or "No response generated.",
            "tools_used": tools_used,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "answer": f"Unable to generate agent response: {exc}",
            "tools_used": [],
            "error": str(exc),
        }


def test_agent_tools() -> Dict[str, object]:
    """Test the four LangChain tools locally across products without requiring an API call."""
    tools_ac = {t.name: t for t in create_product_tools("Air Conditioner")}
    tools_mw = {t.name: t for t in create_product_tools("Microwave Oven")}
    return {
        "ac_tool_names": list(tools_ac.keys()),
        "ac_search_preview": tools_ac["product_knowledge_search"].invoke({"query": "AC not cooling"})[:180],
        "ac_info_preview": tools_ac["product_information"].invoke({"topic": "components"})[:180],
        "mw_troubleshoot_preview": tools_mw["technical_troubleshooting"].invoke({"issue_description": "sparking inside microwave"})[:200],
        "mw_image_no_file": tools_mw["image_analysis"].invoke({"visual_question": "Check door"}),
    }

def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_db_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row access by column name."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_memory_db(db_path: Path = DB_PATH) -> None:
    """Initialize SQLite tables for persistent sessions and chat messages."""
    with closing(_get_db_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_sessions (
                    session_id TEXT PRIMARY KEY,
                    product TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    product TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    user_role TEXT DEFAULT '',
                    language TEXT DEFAULT 'English',
                    image_name TEXT DEFAULT '',
                    video_path TEXT DEFAULT '',
                    tools_used TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
                )
                """
            )
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(chat_messages)").fetchall()
            }
            if "video_path" not in existing_cols:
                conn.execute(
                    "ALTER TABLE chat_messages ADD COLUMN video_path TEXT DEFAULT ''"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON chat_messages(session_id, id)"
            )


def create_chat_session(
    product: str,
    title: Optional[str] = None,
    session_id: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> str:
    """Create a persistent chat session in SQLite and return its session_id."""
    validate_product(product)
    init_memory_db(db_path)
    sid = session_id or f"{PRODUCT_DIRS[product].lower()}_{uuid.uuid4().hex[:10]}"
    now = _utc_now_iso()
    session_title = (title or f"{product} Session").strip()
    with closing(_get_db_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO chat_sessions (session_id, product, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, product, session_title, now, now),
            )
    return sid


def list_chat_sessions(
    product: Optional[str] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, object]]:
    """List saved chat sessions, optionally filtered by product."""
    init_memory_db(db_path)
    query = """
        SELECT s.session_id, s.product, s.title, s.created_at, s.updated_at,
               COUNT(m.id) AS message_count
        FROM chat_sessions s
        LEFT JOIN chat_messages m ON s.session_id = m.session_id
    """
    params: List[object] = []
    if product:
        validate_product(product)
        query += " WHERE s.product = ?"
        params.append(product)
    query += " GROUP BY s.session_id ORDER BY s.updated_at DESC"

    with closing(_get_db_connection(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def save_chat_message(
    session_id: str,
    product: str,
    role: str,
    content: str,
    user_role: str = "",
    language: str = "English",
    image_name: str = "",
    video_path: str = "",
    tools_used: Optional[List[str]] = None,
    db_path: Path = DB_PATH,
) -> None:
    """Persist a user or assistant message in SQLite under the given session."""
    validate_product(product)
    if role not in ("user", "assistant"):
        raise ValueError("Message role must be 'user' or 'assistant'.")

    create_chat_session(product=product, session_id=session_id, db_path=db_path)
    now = _utc_now_iso()
    tools_json = json.dumps(tools_used or [])

    with closing(_get_db_connection(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    session_id, product, role, content, user_role, language, image_name, video_path, tools_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    product,
                    role,
                    content,
                    user_role,
                    language,
                    image_name,
                    video_path,
                    tools_json,
                    now,
                ),
            )
            session_row = conn.execute(
                "SELECT title FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if (
                role == "user"
                and session_row
                and session_row["title"].endswith("Session")
            ):
                short_title = content.strip().replace("\n", " ")[:48]
                if len(content.strip()) > 48:
                    short_title += "..."
                conn.execute(
                    "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (short_title or f"{product} Session", now, session_id),
                )
            else:
                conn.execute(
                    "UPDATE chat_sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )


def get_session_messages(
    session_id: str,
    limit: Optional[int] = None,
    db_path: Path = DB_PATH,
) -> List[Dict[str, object]]:
    """Fetch stored conversation messages for a session in chronological order."""
    init_memory_db(db_path)
    with closing(_get_db_connection(db_path)) as conn:
        if limit and limit > 0:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT id, session_id, product, role, content, user_role, language, image_name, video_path, tools_used, created_at
                    FROM chat_messages
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                ) sub ORDER BY id ASC
                """,
                (session_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_id, product, role, content, user_role, language, image_name, video_path, tools_used, created_at
                FROM chat_messages
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()

    messages: List[Dict[str, object]] = []
    for row in rows:
        item = dict(row)
        try:
            item["tools_used"] = json.loads(item["tools_used"] or "[]")
        except Exception:
            item["tools_used"] = []
        messages.append(item)
    return messages


def get_langchain_chat_history(
    session_id: str,
    max_messages: int = 12,
    db_path: Path = DB_PATH,
) -> List[BaseMessage]:
    """Load recent SQLite messages as LangChain HumanMessage and AIMessage objects."""
    lc_messages: List[BaseMessage] = []
    rows = get_session_messages(session_id, limit=max_messages, db_path=db_path)
    for row in rows:
        if row["role"] == "user":
            lc_messages.append(HumanMessage(content=str(row["content"])))
        else:
            lc_messages.append(AIMessage(content=str(row["content"])))
    return lc_messages


def clear_session_history(session_id: str, db_path: Path = DB_PATH) -> int:
    """Delete all messages in a session while keeping the session record."""
    init_memory_db(db_path)
    with closing(_get_db_connection(db_path)) as conn:
        with conn:
            session_row = conn.execute(
                "SELECT product FROM chat_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            cursor = conn.execute(
                "DELETE FROM chat_messages WHERE session_id = ?",
                (session_id,),
            )
            if session_row:
                conn.execute(
                    "UPDATE chat_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                    (f"{session_row['product']} Session", _utc_now_iso(), session_id),
                )
            return cursor.rowcount


def delete_chat_session(session_id: str, db_path: Path = DB_PATH) -> None:
    """Delete a chat session and all of its stored messages."""
    init_memory_db(db_path)
    with closing(_get_db_connection(db_path)) as conn:
        with conn:
            conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))


def _load_slide_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    """Load a clean Windows TrueType font with safe fallback to Pillow default."""
    candidates = (
        ["arialbd.ttf", "segoeuib.ttf", "calibrib.ttf"]
        if bold
        else ["arial.ttf", "segoeui.ttf", "calibri.ttf"]
    )
    win_fonts = Path(os.environ.get("WINDIR", "C:\\Windows")) / "Fonts"
    for name in candidates:
        font_path = win_fonts / name
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def prepare_urdu_video_script(
    product: str,
    question: str,
    answer: str,
) -> Dict[str, object]:
    """Use Gemini to generate a concise Urdu voiceover script and structured slide bullets."""
    validate_product(product)
    fallback_bullets = [
        line.strip("-*• ").strip()
        for line in answer.splitlines()
        if line.strip()
    ][:5]
    if not fallback_bullets:
        fallback_bullets = [answer[:160]]

    fallback = {
        "urdu_narration": f"PEL {product} technical guide. {answer[:600]}",
        "slides": [
            {
                "title": f"PEL {product} — Key Points",
                "bullets": fallback_bullets[:4],
            }
        ],
    }

    prompt = (
        "Convert the following PEL technical training answer into a JSON object for a short "
        "Urdu explainer video.\n"
        f"Product: {product}\n"
        f"User Question: {question}\n"
        f"Technical Answer:\n{answer}\n\n"
        "Return ONLY valid JSON (no markdown fences) with this exact structure:\n"
        "{\n"
        '  "urdu_narration": "Clear, natural Pakistani Urdu script in Urdu script (3 to 5 sentences, technician-friendly, keeping safety warnings accurate).",\n'
        '  "slides": [\n'
        '    {"title": "Short English Slide Title", "bullets": ["Concise point 1", "Concise point 2", "Concise point 3"]},\n'
        '    {"title": "Safety & Next Steps", "bullets": ["Concise point 1", "Concise point 2"]}\n'
        "  ]\n"
        "}\n"
        "Keep slide titles and bullets in simple English so they render cleanly on slides, "
        "and keep urdu_narration strictly in natural Urdu script for voiceover."
    )

    try:
        llm = init_gemini_llm(temperature=0.2)
        raw_text = extract_message_text(llm.invoke(prompt))
        cleaned_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip())
        parsed = json.loads(cleaned_json)
        narration = str(parsed.get("urdu_narration", "")).strip()
        slides = parsed.get("slides", [])
        if narration and isinstance(slides, list) and slides:
            valid_slides = []
            for s in slides[:3]:
                title = str(s.get("title", f"PEL {product}")).strip() or f"PEL {product}"
                bullets = [str(b).strip() for b in s.get("bullets", []) if str(b).strip()][:4]
                if bullets:
                    valid_slides.append({"title": title, "bullets": bullets})
            if valid_slides:
                return {"urdu_narration": narration, "slides": valid_slides}
    except Exception:
        pass
    return fallback


async def _edge_tts_to_file(text: str, output_path: Path, voice: str = "ur-PK-AsadNeural") -> None:
    """Synthesize speech to an MP3 file using edge-tts."""
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_path))


def synthesize_urdu_audio(urdu_text: str, output_mp3: Path) -> str:
    """Generate Urdu voiceover MP3 using edge-tts (ur-PK) with gTTS fallback."""
    text = (urdu_text or "").strip()
    if not text:
        raise ValueError("Cannot synthesize empty Urdu narration.")

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(lambda: asyncio.run(_edge_tts_to_file(text, output_mp3))).result(timeout=10)
        if output_mp3.exists() and output_mp3.stat().st_size > 0:
            return "edge-tts (ur-PK-AsadNeural)"
    except Exception:
        pass

    tts = gTTS(text=text, lang="ur")
    tts.save(str(output_mp3))
    return "gTTS (ur)"


def _render_training_slide(
    product: str,
    slide_title: str,
    bullets: List[str],
    slide_index: int,
    total_slides: int,
    diagram_path: Optional[Path],
    output_png: Path,
) -> None:
    """Render a 1280x720 HD training slide combining text bullets and a product image."""
    width, height = 1280, 720
    img = Image.new("RGB", (width, height), color=(18, 24, 38))
    draw = ImageDraw.Draw(img)

    draw.rectangle([(0, 0), (width, 96)], fill=(19, 78, 158))
    header_font = _load_slide_font(30, bold=True)
    sub_font = _load_slide_font(20, bold=False)
    title_font = _load_slide_font(34, bold=True)
    bullet_font = _load_slide_font(24, bold=False)
    footer_font = _load_slide_font(18, bold=False)

    draw.text((44, 28), f"PEL AI Technical Trainer  |  {product}", font=header_font, fill=(255, 255, 255))
    draw.text((width - 170, 34), f"Slide {slide_index}/{total_slides}", font=sub_font, fill=(210, 230, 255))

    has_diagram = diagram_path is not None and diagram_path.exists()
    text_max_x = 740 if has_diagram else width - 60
    draw.rounded_rectangle([(40, 126), (text_max_x, height - 68)], radius=18, fill=(28, 37, 56))
    draw.text((68, 150), slide_title[:52], font=title_font, fill=(102, 178, 255))

    y_cursor = 220
    wrap_chars = 44 if has_diagram else 76
    for bullet in bullets[:4]:
        wrapped = textwrap.wrap(bullet, width=wrap_chars)
        for line_i, line in enumerate(wrapped[:3]):
            prefix = "• " if line_i == 0 else "  "
            draw.text((68, y_cursor), f"{prefix}{line}", font=bullet_font, fill=(235, 240, 248))
            y_cursor += 34
        y_cursor += 14
        if y_cursor > height - 110:
            break

    if has_diagram and diagram_path is not None:
        panel_box = (770, 126, width - 40, height - 68)
        draw.rounded_rectangle(panel_box, radius=18, fill=(28, 37, 56))
        try:
            with Image.open(diagram_path) as diag:
                diag_rgb = diag.convert("RGB")
                max_w = (width - 40) - 770 - 28
                max_h = (height - 68) - 126 - 28
                diag_rgb.thumbnail((max_w, max_h))
                paste_x = 770 + 14 + (max_w - diag_rgb.width) // 2
                paste_y = 126 + 14 + (max_h - diag_rgb.height) // 2
                img.paste(diag_rgb, (paste_x, paste_y))
        except Exception:
            pass

    draw.text(
        (44, height - 42),
        "Urdu Audio Explanation  •  Grounded in Official PEL Training Manuals",
        font=footer_font,
        fill=(155, 170, 195),
    )
    img.save(str(output_png), format="PNG")


def generate_urdu_answer_video(
    product: str,
    question: str,
    answer: str,
    active_image_path: Optional[str] = None,
) -> Dict[str, object]:
    """Create an Urdu-narrated MP4 training video from a chatbot answer."""
    validate_product(product)
    gen_dir = get_product_paths(product)["videos"] / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    temp_mp3 = gen_dir / f"_tmp_{run_id}.mp3"
    out_mp4 = gen_dir / f"pel_urdu_{run_id}.mp4"
    temp_pngs: List[Path] = []
    audio_clip = None
    final_video = None
    slide_clips = []

    try:
        script_data = prepare_urdu_video_script(product, question, answer)
        urdu_narration = str(script_data["urdu_narration"])
        slides = list(script_data["slides"])

        tts_engine = synthesize_urdu_audio(urdu_narration, temp_mp3)

        diagram_candidates: List[Path] = []
        if active_image_path and Path(active_image_path).exists():
            diagram_candidates.append(Path(active_image_path))
        for img_info in list_product_images(product):
            p = Path(str(img_info["path"]))
            if p not in diagram_candidates:
                diagram_candidates.append(p)

        for idx, slide in enumerate(slides):
            png_path = gen_dir / f"_tmp_{run_id}_slide_{idx}.png"
            diag = diagram_candidates[idx % len(diagram_candidates)] if diagram_candidates else None
            _render_training_slide(
                product=product,
                slide_title=str(slide["title"]),
                bullets=list(slide["bullets"]),
                slide_index=idx + 1,
                total_slides=len(slides),
                diagram_path=diag,
                output_png=png_path,
            )
            temp_pngs.append(png_path)

        audio_clip = AudioFileClip(str(temp_mp3))
        total_duration = max(float(audio_clip.duration or 4.0), 3.0)
        per_slide_duration = total_duration / len(temp_pngs)

        for png_path in temp_pngs:
            clip = ImageClip(str(png_path)).with_duration(per_slide_duration)
            slide_clips.append(clip)

        final_video = concatenate_videoclips(slide_clips, method="compose").with_audio(audio_clip)
        final_video.write_videofile(
            str(out_mp4),
            fps=2,
            codec="libx264",
            audio_codec="aac",
            preset="ultrafast",
            ffmpeg_params=["-tune", "stillimage", "-pix_fmt", "yuv420p"],
            logger=None,
        )

        return {
            "ok": True,
            "video_path": str(out_mp4),
            "urdu_script": urdu_narration,
            "tts_engine": tts_engine,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "video_path": "",
            "urdu_script": "",
            "tts_engine": "",
            "error": f"Urdu video generation failed: {exc}",
        }
    finally:
        for c in slide_clips:
            try:
                c.close()
            except Exception:
                pass
        if final_video is not None:
            try:
                final_video.close()
            except Exception:
                pass
        if audio_clip is not None:
            try:
                audio_clip.close()
            except Exception:
                pass
        temp_mp3.unlink(missing_ok=True)
        for p in temp_pngs:
            p.unlink(missing_ok=True)


def ask_pel_trainer(
    session_id: str,
    product: str,
    query: str,
    user_role: str = "Field Technician",
    language: str = "English",
    active_image_path: Optional[str] = None,
    generate_video: bool = True,
    db_path: Path = DB_PATH,
) -> Dict[str, object]:
    """Run an agent turn with SQLite memory, optionally generate an Urdu video, and persist."""
    validate_product(product)
    create_chat_session(product=product, session_id=session_id, db_path=db_path)
    history_messages = get_langchain_chat_history(session_id, max_messages=10, db_path=db_path)

    result = run_agent_query(
        product=product,
        query=query,
        user_role=user_role,
        language=language,
        chat_history=history_messages,
        active_image_path=active_image_path,
    )

    result["video_path"] = ""
    result["video_error"] = None

    if result["ok"]:
        video_path = ""
        if generate_video:
            vid_res = generate_urdu_answer_video(
                product=product,
                question=query.strip(),
                answer=str(result["answer"]),
                active_image_path=active_image_path,
            )
            if vid_res["ok"]:
                video_path = str(vid_res["video_path"])
                result["video_path"] = video_path
            else:
                result["video_error"] = vid_res["error"]

        image_name = Path(active_image_path).name if active_image_path else ""
        save_chat_message(
            session_id=session_id,
            product=product,
            role="user",
            content=query.strip(),
            user_role=user_role,
            language=language,
            image_name=image_name,
            db_path=db_path,
        )
        save_chat_message(
            session_id=session_id,
            product=product,
            role="assistant",
            content=str(result["answer"]),
            user_role=user_role,
            language=language,
            image_name=image_name,
            video_path=video_path,
            tools_used=list(result.get("tools_used", [])),
            db_path=db_path,
        )

    return result


def test_sqlite_memory() -> Dict[str, object]:
    """Test SQLite session creation, persistence, isolation, LangChain history, and clearing."""
    test_db = BASE_DIR / "test_memory_check.db"
    if test_db.exists():
        test_db.unlink()

    s1 = create_chat_session("Air Conditioner", session_id="test_ac_1", db_path=test_db)
    s2 = create_chat_session("Refrigerator", session_id="test_ref_1", db_path=test_db)

    save_chat_message(s1, "Air Conditioner", "user", "AC cooling kam kar raha hai", language="Urdu", db_path=test_db)
    save_chat_message(s1, "Air Conditioner", "assistant", "Air filter aur outdoor coil check karein.", tools_used=["technical_troubleshooting"], db_path=test_db)
    save_chat_message(s2, "Refrigerator", "user", "Fridge compressor noise", db_path=test_db)

    lc_hist_s1 = get_langchain_chat_history(s1, db_path=test_db)
    lc_hist_s2 = get_langchain_chat_history(s2, db_path=test_db)

    cleared_count = clear_session_history(s1, db_path=test_db)
    after_clear_s1 = get_session_messages(s1, db_path=test_db)
    after_clear_s2 = get_session_messages(s2, db_path=test_db)

    test_db.unlink(missing_ok=True)
    return {
        "s1_lc_count": len(lc_hist_s1),
        "s1_first_type": type(lc_hist_s1[0]).__name__,
        "s2_lc_count": len(lc_hist_s2),
        "cleared_count": cleared_count,
        "after_clear_s1": len(after_clear_s1),
        "after_clear_s2_preserved": len(after_clear_s2),
    }


if __name__ == "__main__":
    print("=== Step 3 Init Check ===")
    print(test_initializations())
    print("=== Step 4 RAG Pipeline Check ===")
    print(test_rag_pipeline())
    print("=== Step 5 Tools Check ===")
    print(test_agent_tools())
    print("=== Step 6 SQLite Memory Check ===")
    print(test_sqlite_memory())
