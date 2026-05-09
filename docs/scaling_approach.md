# MedScript AI — Scaling & Architecture Document

> Strategies for scaling the medical prescription OCR system from a single local app
> to a production-grade, multi-hospital, cloud-deployed healthcare platform.

---

## 1. Horizontal Scaling

### Stateless Services
The OCR and LLM services are stateless by design — each request carries all required context. This enables trivial horizontal scaling:

- Deploy multiple container replicas behind a load balancer (e.g. AWS ALB, NGINX)
- Scale OCR workers and LLM inference nodes independently
- Use Kubernetes Horizontal Pod Autoscaler (HPA) tied to CPU / GPU utilisation

### Load Balancing Strategy
```
Client → API Gateway (Kong / AWS API GW)
              ↓
       Load Balancer (round-robin / least-connections)
        ↙         ↓         ↘
  OCR Pod 1   OCR Pod 2   OCR Pod N
        ↓         ↓         ↓
   LLM Service (shared GPU pool)
```

### Session Management
- Store user session state in Redis (not in-process memory)
- Use sticky sessions only if Streamlit frontend requires it; prefer stateless REST API

---

## 2. Asynchronous Processing Queue

### Problem
OCR + LLM inference can take 15–60 seconds. Synchronous HTTP calls will time out under load.

### Solution: Message Queue Architecture
```
Client → REST API → Celery Worker Queue (Redis / RabbitMQ)
                          ↓
                  OCR Worker → LLM Worker → Result Store (Redis/PostgreSQL)
                          ↓
                 Client polls /status/{job_id} → GET /result/{job_id}
```

### Technologies
- **Celery** — Distributed task queue for Python
- **Redis** — Fast in-memory broker + result backend
- **RabbitMQ** — For hospitals needing durable message delivery guarantees
- **Flower** — Celery task monitoring dashboard

### Task Pipeline
```python
@celery.task
def process_prescription(image_bytes: bytes, settings: dict) -> dict:
    preprocessed = preprocess_image(image_bytes, **settings)
    ocr_text, _ = extract_text(preprocessed)
    raw_llm = parse_with_llm(ocr_text)
    return format_output(raw_llm)
```

---

## 3. Microservices Architecture

Break the monolith into independently deployable services:

| Service | Responsibility | Technology |
|---------|--------------|-----------|
| **api-gateway** | Auth, routing, rate limiting | Kong / FastAPI |
| **ocr-service** | Image preprocessing + EasyOCR | Python + FastAPI |
| **llm-service** | Ollama / vLLM inference | Python + FastAPI |
| **formatter-service** | JSON validation + normalisation | Python + FastAPI |
| **storage-service** | Persistence, file management | FastAPI + PostgreSQL + S3 |
| **frontend** | Streamlit / React dashboard | Streamlit / Next.js |
| **notification-service** | Alerts, emails, webhooks | FastAPI + Celery |

### Inter-service Communication
- **Synchronous**: REST (HTTP/2) or gRPC for low-latency calls
- **Asynchronous**: Kafka or RabbitMQ for pipeline steps
- **Service discovery**: Kubernetes DNS or Consul

---

## 4. OCR Optimisation

### Multi-engine Fallback
```python
def extract_with_fallback(image):
    try:
        return easyocr_extract(image)           # Primary
    except LowConfidenceError:
        return tesseract_extract(image)          # Fallback
    except Exception:
        return azure_cognitive_services(image)   # Cloud fallback
```

### Pre-processing Parallelism
- Parallelise preprocessing steps using `concurrent.futures.ThreadPoolExecutor`
- Use image streaming to start OCR before full preprocessing finishes

### Caching
- Cache OCR results for identical image hashes (SHA-256)
- TTL-based Redis cache to avoid reprocessing the same prescription twice

### Batch OCR
- Accept ZIP uploads of multiple prescriptions
- Process in parallel batches of 4–8 images

---

## 5. GPU Inference

### EasyOCR GPU
```python
# Enable CUDA in OCR reader
reader = easyocr.Reader(['en'], gpu=True)
```

### LLM GPU Inference

**Option A — Ollama with GPU (local/on-premise)**
```bash
# Ollama auto-detects NVIDIA GPU via CUDA
ollama run llama3  # Automatically uses GPU if available
```

**Option B — vLLM (production GPU serving)**
```bash
python -m vllm.entrypoints.api_server \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --tensor-parallel-size 2  # Multi-GPU
```

**Option C — Cloud GPU**
- AWS EC2 `g4dn.xlarge` (NVIDIA T4, ~$0.53/hr)
- GCP `n1-standard-4` + NVIDIA T4 GPU
- Azure `NC6s_v3` (NVIDIA V100)

### Performance Targets

| Setup | OCR Time | LLM Time | Total |
|-------|----------|----------|-------|
| CPU only | 8–15s | 30–60s | ~60s |
| CPU OCR + GPU LLM | 8–15s | 3–8s | ~20s |
| GPU OCR + GPU LLM | 1–3s | 3–8s | ~8s |

---

## 6. Multi-Hospital Deployment

### Deployment Models

**Model A — Centralised SaaS**
```
Hospital A ─┐
Hospital B ─┤─→ Central Cloud Platform ─→ Shared GPU Pool
Hospital C ─┘              ↓
                   Tenant-isolated storage
```

**Model B — Federated On-Premise**
```
[Hospital A: Local K8s cluster] ←─→ [Central Registry]
[Hospital B: Local K8s cluster] ←─→ [Central Registry]
                                           ↑
                               Shared model updates + monitoring
```

### Tenant Isolation
- Each hospital gets a dedicated namespace in Kubernetes
- Data is never co-mingled: separate PostgreSQL schemas per tenant
- API keys scoped to tenant; JWT includes `hospital_id` claim

---

## 7. Patient Privacy & Data Security

### Data Minimisation
- Strip EXIF metadata from uploaded images immediately
- Do not log OCR text or LLM input/output containing PII
- Implement auto-deletion of uploaded images after processing (configurable TTL)

### Encryption
- **In transit**: TLS 1.3 for all HTTP traffic
- **At rest**: AES-256 encryption for database fields and S3 buckets
- **Key management**: AWS KMS / HashiCorp Vault

### PII Masking (Post-processing)
```python
def mask_pii(text: str) -> str:
    # Remove names, dates, addresses before logging
    text = re.sub(r'\b[A-Z][a-z]+ [A-Z][a-z]+\b', '[NAME]', text)
    text = re.sub(r'\b\d{2}/\d{2}/\d{4}\b', '[DATE]', text)
    return text
```

### Compliance Frameworks
| Regulation | Region | Key Requirements |
|-----------|--------|-----------------|
| HIPAA | USA | PHI encryption, audit logs, BAA |
| GDPR | EU | Consent, right to erasure, DPA |
| DPDP Act | India | Consent, data localisation |
| HL7 FHIR | Global | Interoperability standard |

---

## 8. Role-Based Access Control (RBAC)

### Roles

| Role | Permissions |
|------|-------------|
| `admin` | Full system access, user management |
| `doctor` | Upload, view, download own + assigned patients |
| `pharmacist` | View prescription output, flag errors |
| `nurse` | Upload only, view status |
| `auditor` | Read-only access to audit logs |

### Implementation
- JWT tokens with role claims
- FastAPI dependency injection for role checking:

```python
@router.post("/process")
async def process_prescription(
    file: UploadFile,
    current_user: User = Depends(require_role("doctor", "nurse"))
):
    ...
```

---

## 9. Audit Logging

### What to Log

Every significant event must be logged with:
- `timestamp` (ISO 8601, UTC)
- `user_id` and `role`
- `hospital_id`
- `action` (UPLOAD, PROCESS, VIEW, DOWNLOAD, DELETE)
- `resource_id` (prescription job ID)
- `ip_address` (hashed)
- `outcome` (SUCCESS / FAILURE)

### Storage
- **Hot logs** (30 days): Elasticsearch for fast querying
- **Cold logs** (7 years): S3 Glacier for HIPAA retention compliance
- **Alerting**: CloudWatch / Grafana alerts on anomalous access patterns

### Immutability
- Write logs to append-only S3 buckets with Object Lock
- Hash each log entry; store hash chain for tamper evidence

---

## 10. Cloud Deployment

### Recommended Stack

```
┌────────────────────────────────────────────────────────┐
│                    AWS Deployment                       │
├────────────────────────────────────────────────────────┤
│ Route 53 → CloudFront → ALB                           │
│   ↓                                                    │
│ EKS Cluster (OCR + LLM + API pods)                    │
│   ↓                                                    │
│ ElastiCache (Redis) ← SQS / RabbitMQ                  │
│   ↓                                                    │
│ RDS PostgreSQL (multi-AZ) + S3 (image storage)        │
│   ↓                                                    │
│ CloudWatch + X-Ray (observability)                    │
└────────────────────────────────────────────────────────┘
```

### Containerisation

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Infrastructure as Code
- **Terraform** for cloud resource provisioning
- **Helm charts** for Kubernetes deployments
- **GitHub Actions** for CI/CD pipeline

---

## 11. Database Scaling

### Schema Design

```sql
CREATE TABLE prescriptions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    hospital_id UUID NOT NULL,
    patient_id  UUID,
    uploaded_by UUID NOT NULL,
    image_s3_key TEXT,
    ocr_text    TEXT,
    structured_json JSONB,
    confidence  NUMERIC(5,2),
    created_at  TIMESTAMPTZ DEFAULT NOW(),
    deleted_at  TIMESTAMPTZ  -- soft delete
);

CREATE INDEX idx_prescriptions_hospital ON prescriptions(hospital_id);
CREATE INDEX idx_prescriptions_created ON prescriptions(created_at DESC);
```

### Scaling Strategies
- **Read replicas** for reporting and audit dashboards
- **Table partitioning** by `created_at` (monthly partitions)
- **JSONB indexing** on frequently queried structured fields
- **pgBouncer** connection pooling
- **Citus** for horizontal PostgreSQL sharding across hospitals

---

## 12. Multilingual Support

### OCR Languages
EasyOCR supports 80+ languages. Add languages to the reader:
```python
reader = easyocr.Reader(['en', 'hi', 'ta', 'ar', 'zh'])
```

### LLM Multilingual Prompts
Use language-specific system prompts:
```python
SYSTEM_PROMPTS = {
    "en": "You are a medical prescription parser...",
    "hi": "आप एक चिकित्सा प्रिस्क्रिप्शन पार्सर हैं...",
    "ta": "நீங்கள் ஒரு மருத்துவ மருந்து அலசுபவர்...",
}
```

### Language Detection
```python
from langdetect import detect
detected_lang = detect(ocr_text)
prompt = SYSTEM_PROMPTS.get(detected_lang, SYSTEM_PROMPTS["en"])
```

### Considerations
- Medical terminology varies significantly across languages
- Drug names may be transliterated; normalise to INN (International Nonproprietary Names)
- Date and number formats differ by locale

---

## 13. Healthcare Compliance Considerations

### HIPAA (USA)
- Sign a Business Associate Agreement (BAA) with cloud providers
- Implement minimum-necessary access controls
- Conduct annual security risk assessments
- Breach notification within 60 days

### GDPR (EU)
- Obtain explicit consent before processing prescription data
- Implement right-to-erasure (delete all associated data)
- Appoint a Data Protection Officer (DPO) if processing at scale
- Data residency: store EU patient data in EU regions

### India DPDP Act 2023
- Obtain consent for sensitive personal data (health data)
- Store data in India unless explicit cross-border transfer consent obtained
- Provide data principal with access and correction rights

### ISO 27001
- Implement an Information Security Management System (ISMS)
- Annual penetration testing
- Vendor risk assessments

### FDA / CE Marking (if used clinically)
- Software as a Medical Device (SaMD) classification may apply
- Requires clinical validation, QMS (ISO 13485), and regulatory approval
- Document design controls, risk management (ISO 14971), and usability testing

---

*Last updated: 2024 | Version 1.0 | MedScript AI Engineering Team*
