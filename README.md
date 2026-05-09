# 💊 MedScript AI — Medical Prescription OCR System

> AI-powered prescription processing: upload an image, extract text, get structured JSON.

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)](https://streamlit.io)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-1.7-green)](https://github.com/JaidedAI/EasyOCR)
[![Ollama](https://img.shields.io/badge/Ollama-Llama3-orange)](https://ollama.ai)

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Problem Statement](#problem-statement)
3. [Architecture](#architecture)
4. [Workflow](#workflow)
5. [Tech Stack](#tech-stack)
6. [Installation](#installation)
7. [Ollama Setup](#ollama-setup)
8. [How to Run](#how-to-run)
9. [Example Input/Output](#example-inputoutput)
10. [Limitations](#limitations)
11. [Future Improvements](#future-improvements)
12. [Scalability](#scalability)

---

## 🏥 Project Overview

MedScript AI is a locally-running, AI-powered system for extracting and structuring information from medical prescriptions. It combines:

- **EasyOCR** for robust text extraction from prescription images
- **OpenCV** for image preprocessing (denoising, deskewing, contrast enhancement)
- **Ollama + Llama3** with regex-based fallback parsing for robust structured extraction
- **Streamlit** for a professional, healthcare-themed web dashboard

---

## ❗ Problem Statement

Manually transcribing handwritten or printed medical prescriptions is:
- **Time-consuming** — pharmacy staff spend significant time re-entering data
- **Error-prone** — transcription errors can lead to dangerous medication mistakes
- **Unstructured** — information is buried in free-form text

MedScript AI automates this pipeline, extracting patient info, diagnoses, medications, dosages, and follow-up instructions in a structured, machine-readable format.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Streamlit Dashboard                        │
│  ┌──────────────┐  ┌─────────────────┐  ┌──────────────────┐  │
│  │ Image Upload │→ │ Image Preview   │  │  Results Display │  │
│  └──────┬───────┘  └─────────────────┘  └──────────────────┘  │
└─────────┼───────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Preprocessing Pipeline                        │
│  Grayscale → Denoise → Deskew → Threshold → CLAHE → Sharpen    │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                       OCR Engine                                 │
│                    EasyOCR (English)                             │
│           Confidence Filter → Sort → Assemble Text              │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                      LLM Structuring                             │
│              Ollama (localhost:11434) + Llama3                  │
│         System Prompt → User Prompt → JSON Response             │
└─────────────────────────┬───────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│               JSON Formatter + Validator                         │
│         Normalise → Validate → Save → Display / Download        │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔄 Workflow

1. **Upload** — User drags and drops a prescription image (JPG/PNG/etc.)
2. **Preprocess** — OpenCV pipeline enhances image quality for OCR
3. **OCR** — EasyOCR extracts raw text with confidence scoring
4. **LLM Parse** — Llama3 structures the OCR text into a JSON schema
5. **Format & Validate** — Output is normalised and validated
6. **Display** — Dashboard shows OCR text, structured JSON, metrics
7. **Download** — User downloads the JSON result

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Frontend | Streamlit 1.35 | Dashboard UI |
| OCR Engine | EasyOCR 1.7 | Text extraction |
| Image Processing | OpenCV 4.9, Pillow 10 | Preprocessing |
| LLM | Llama3 via Ollama | JSON structuring |
| HTTP Client | Requests 2.32 | Ollama API calls |
| Data | Pandas 2.2 | Table display |
| Validation | Pydantic 2.7 | Schema validation |
| Numerics | NumPy 1.26 | Array operations |

---

## ⚙️ Installation

### Prerequisites

- Python 3.9 or higher
- pip
- [Ollama](https://ollama.ai) installed locally

### Steps

```bash
# 1. Clone or download the project
Download the repository ZIP and extract locally.


# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Linux/macOS
# venv\Scripts\activate        # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🦙 Ollama Setup

### Install Ollama

```bash
# macOS / Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Windows: Download from https://ollama.ai/download
```

### Pull Llama3

```bash
ollama pull llama3
```

### Start Ollama Server

```bash
ollama serve
# Runs at http://localhost:11434
```

### Verify

```bash
ollama list   # Should show: llama3
curl http://localhost:11434/api/tags   # JSON response
```

---

## 🚀 How to Run

```bash
# Ensure Ollama is running in another terminal: ollama serve

streamlit run app.py
```

Open your browser to **http://localhost:8501**

---

## 📥 Example Input / Output

### Input
A scanned prescription image containing:
```
Dr. Sarah Johnson, MD
Patient: John Smith, Age: 45, Male
Symptoms: Hypertension, Mild Headache
Rx:
  Amlodipine 5mg — Once daily
  Metoprolol 50mg — Twice daily
Follow-up in 2 weeks. Monitor BP daily.
```

### Output JSON

```json
{
  "customer_information": {
    "name": "John Smith",
    "age": "45",
    "gender": "Male"
  },
  "symptoms": [
    "Hypertension",
    "Mild Headache"
  ],
  "prescriptions": [
    {
      "medicine": "Amlodipine",
      "dosage": "5mg",
      "frequency": "Once daily"
    },
    {
      "medicine": "Metoprolol",
      "dosage": "50mg",
      "frequency": "Twice daily"
    }
  ],
  "next_steps": [
    "Follow-up in 2 weeks",
    "Monitor BP daily"
  ],
  "confidence_score": "92%"
}
```

---
## 🖼️ Dashboard Screenshots

![uploaded prescription and pre-processed](image.png)
![ocr texts found](image-1.png)
![structured output](image-2.png)
![structured output](image-3.png)
![raw json output](image-4.png)


## ⚠️ Limitations

- **Handwriting** — EasyOCR struggles with cursive/handwritten prescriptions; printed text works best.
- **Image quality** — Very low-resolution (<100 DPI) or heavily crumpled images reduce accuracy.
- **Hallucination** — Temperature=0 minimises hallucination but cannot eliminate it entirely.
- **Languages** — Default English only; multilingual requires model tuning.
- **GPU** — CPU inference is slow (~15–45 seconds per image); GPU recommended for production.
- **Privacy** — No data encryption at rest; add TLS + encryption before clinical use.
- **Clinical safety** — NOT validated for clinical use. Always verify output with a licensed professional.

---

## 🔮 Future Improvements

- [ ] Handwriting model fine-tuning on prescription datasets
- [ ] Multi-language support (Hindi, Tamil, Arabic, etc.)
- [ ] GPU/CUDA EasyOCR and Ollama inference
- [ ] Batch processing for multiple prescriptions
- [ ] FHIR R4 compliant JSON output
- [ ] EHR integration (Epic, Cerner)
- [ ] Patient de-identification / PII masking
- [ ] Drug interaction checker via external API
- [ ] Audit logging + role-based access control
- [ ] Docker containerisation
- [ ] Cloud deployment (AWS/GCP/Azure)

---

## 📈 Scalability

See [docs/scaling_approach.md](docs/scaling_approach.md) for a detailed document covering horizontal scaling, microservices, GPU inference, multi-hospital deployment, healthcare compliance, and more.

---

## 📄 License

MIT License — See LICENSE file for details.

---

> ⚕️ **Disclaimer:** MedScript AI is for demonstration and research purposes only. It is not a medical device and must not be used for clinical decision-making without appropriate validation and regulatory approval.
