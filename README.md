# PEL AI Technical Trainer

An AI-powered technical training and support assistant for selected PEL
home appliances. It combines product-specific PDF retrieval, a LangChain
agent, image analysis, voice transcription, persistent chat sessions,
and Urdu training-video generation.

## Supported Products

-   Air Conditioner
-   Refrigerator
-   Microwave Oven

## Features

### Technical Assistant

-   Ask product-related questions in English or Urdu.
-   Select the product, user role, and response language.
-   Uses a LangChain agent with four product-scoped tools: product
    knowledge search, product information, technical troubleshooting,
    and image analysis.
-   Retrieves relevant content from the selected product's PDF knowledge
    library.

### PDF Knowledge Library (RAG)

-   Upload product training PDFs from the Streamlit sidebar.
-   Build or rebuild a product-specific FAISS index.
-   Load PDF content with PyMuPDFLoader.
-   Split documents into chunks and retrieve relevant passages using
    Hugging Face sentence-transformer embeddings
    (`sentence-transformers/all-MiniLM-L6-v2`).
-   The assistant is instructed to prioritize loaded PEL documentation
    and not invent specifications, error codes, warranty policies, or
    repair procedures.

### Image Analysis

-   Upload a product image or select an existing product image/diagram.
-   Analyze visible components and external issues using Gemini Vision.
-   Attach an image to a chat session for follow-up questions.
-   The assistant distinguishes visible observations from confirmed
    internal faults.

### Voice Transcription

-   Record a question using the microphone or upload an audio file.
-   Transcribe audio using Hugging Face Whisper (Inference API when
    available, with a local Transformers pipeline fallback).
-   Review or edit the transcript before sending it to chat.

### Persistent Chat Sessions

-   Store sessions and messages in SQLite.
-   Create, switch, clear, and delete sessions.
-   Keep sessions associated with the selected product.
-   Store message metadata, including role, language, image name, video
    path, and tools used.

### Urdu Training Video Generation

-   Generate Urdu narration and slide content for an assistant answer.
-   Create speech using Edge TTS, with gTTS as a fallback.
-   Render slides with Pillow and combine them with audio using MoviePy.
-   Play and download generated MP4 videos in the chat interface.

**Note:** This feature creates narrated slide-based training videos, not
fully animated AI video footage. Automatic video generation is enabled
by default and can be disabled in the sidebar.

## Technology Stack

  Area                     Technology
  ------------------------ -------------------------------------
  Language                 Python
  Frontend                 Streamlit
  Agent framework          LangChain
  LLM and image analysis   Google Gemini
  Embeddings               Hugging Face Sentence Transformers
  Vector store             FAISS
  PDF loading              PyMuPDFLoader
  Speech recognition       Hugging Face Whisper / Transformers
  Text-to-speech           Edge TTS, gTTS fallback
  Video generation         MoviePy, Pillow, FFmpeg
  Conversation memory      SQLite
  Environment variables    python-dotenv

## Project Structure

``` text
PEL-AI-Technical-Trainer/
├── app.py                  # Streamlit frontend
├── main.py                 # Backend, agent, RAG, memory, audio and video logic
├── .env                    # API credentials (create locally; do not commit)
├── pel_trainer_memory.db   # SQLite database (created at runtime)
└── data/
    └── ...                 # Product-wise PDFs, images and generated videos
```

The backend uses product-specific data directories under `data/`. Keep
the directory names and layout expected by `main.py`.

## Installation

### 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PEL-AI-Technical-Trainer
```

### 2. Create a virtual environment

**Windows PowerShell**

``` powershell
python -m venv env
.\env\Scripts\Activate.ps1
```

**Linux/macOS**

``` bash
python -m venv env
source env/bin/activate
```

### 3. Install dependencies

``` bash
pip install streamlit python-dotenv numpy edge-tts gTTS huggingface-hub moviepy pillow transformers langchain langchain-community langchain-core langchain-google-genai langchain-huggingface langchain-text-splitters faiss-cpu sentence-transformers imageio-ffmpeg pymupdf
```

Use mutually compatible package versions if your Python environment
reports dependency conflicts.

### 4. Configure API credentials

Create a `.env` file in the project root:

``` env
GOOGLE_API_KEY=your_gemini_api_key
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token
GEMINI_MODEL=gemini-2.5-flash
HF_WHISPER_MODEL=openai/whisper-tiny
```

-   `GOOGLE_API_KEY` is required for Gemini responses and image
    analysis. The backend also accepts `GEMINI_API_KEY`.
-   `HUGGINGFACEHUB_API_TOKEN` is used for authenticated Hugging Face
    access. The backend also recognizes `HF_TOKEN` and
    `HUGGINGFACE_API_KEY`.
-   `GEMINI_MODEL` and `HF_WHISPER_MODEL` are optional model overrides.

**Never commit your real `.env` file or API keys to GitHub.**

### 5. Add product documents

Run the app, select a product, and use **PDF Knowledge Library** to
upload its training PDFs. Select **Save & Rebuild Index** to create or
update the FAISS index. Document-grounded answers depend on the PDFs and
indexes available to the application.

### 6. Run the application

``` bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## How to Use

1.  Launch the application.
2.  Select a product, user role, and response language in the sidebar.
3.  Upload product PDFs and build the FAISS index if required.
4.  Ask a question in **Technical Assistant Chat**.
5.  Use **Image Analysis** to inspect an uploaded image or existing
    diagram.
6.  Use **Audio Transcription** to record or upload a voice question,
    then send the transcript to chat.
7.  Enable or disable automatic Urdu video generation.
8.  Manage previous conversations from the sidebar.

## Safety and Scope

-   The assistant is instructed to focus on the selected product and
    prioritize loaded PEL documentation.
-   It should state when information is unavailable in the loaded
    documents.
-   It must not instruct users to touch live electrical components or
    open microwave ovens.
-   Dangerous internal electrical or refrigerant repairs should be
    referred to qualified technicians.
-   An image can show visible details but cannot, by itself, confirm an
    internal electrical or mechanical fault.

This application is a technical training aid. Always follow official
product documentation and applicable workplace safety procedures.

## Important Notes

-   A valid Gemini API key is required for Gemini-powered responses and
    image analysis.
-   Hugging Face access may require a token depending on the model and
    inference route.
-   First-time model use may download model files and require additional
    time and disk space.
-   Audio transcription and video generation depend on the required
    packages and runtime support.
-   Uploaded files, generated videos, and the SQLite database are stored
    locally according to the backend paths.
-   Python syntax validation does not guarantee that every external
    service or end-to-end workflow is configured correctly.

## Author

**Ali Raza**\
Bachelor of Software Engineering\
University of Sahiwal
