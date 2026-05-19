# PromptCraft: Parameter-Efficient Prompt Enhancement

## 🚀 Project Overview
**PromptCraft** is a Generative AI project focused on enhancing short, vague user prompts into detailed, descriptive instructions suitable for high-quality image generation. The project leverages **Fine-Tuning** with **LoRA (Low-Rank Adaptation)** on the **Flan-T5** model to achieve high performance with minimal computational overhead.

This project was developed as a comprehensive demonstration of LLM lifecycle management, including dataset preprocessing, PEFT fine-tuning, quantitative evaluation, and production-ready deployment with a vector database and web UI.

---

## 🛠️ Key Features & Technical Highlights

### 1. Model & Fine-Tuning (PEFT/QLoRA)
- **Base Model:** `google/flan-t5-small`
- **Technique:** 4-bit Quantized Low-Rank Adaptation (QLoRA) via `peft` and `bitsandbytes`.
- **Justification:** QLoRA allows for even more efficient fine-tuning by quantizing the base model to 4-bit, significantly reducing memory usage and allowing for larger models to be fine-tuned on modest hardware.
- **Task:** Sequence-to-Sequence (Seq2Seq) prompt enhancement.

### 2. Dataset & Preprocessing
- **Dataset:** `gokaygokay/prompt-enhancer-dataset` (from HuggingFace Hub).
- **Preprocessing:** Custom tokenization pipeline with specific prefixing ("Enhance this prompt: ") and padding management.
- **Split:** Proper training and test split for unbiased evaluation.

### 3. Quantitative Evaluation
- **Metrics:** ROUGE (L) and BLEU (SacreBLEU).
- **Comparison:** Automated benchmarking comparing the Baseline Pre-trained model against the LoRA Fine-tuned model.

### 4. Vector Database Integration
- **Technology:** **ChromaDB**.
- **Usage:** Stores generated prompts and user feedback. This enables semantic search of history and qualitative error analysis (identifying failure cases).

### 5. Frontend Dashboard
- **Technology:** **Streamlit**.
- **Features:** Side-by-side model comparison, real-time inference, and a history/feedback loop for continuous improvement.

---

## 📁 Project Structure
```text
GENAI/
├── main.py            # Training, Inference, and Evaluation logic
├── dashboard.py       # Streamlit Web UI
├── database.py        # ChromaDB integration layer
├── explore.py         # Dataset exploration script
├── requirements.txt   # Project dependencies
└── README.md          # Project documentation
```

---

## 🚀 Getting Started

### Installation
```bash
pip install -r requirements.txt
```

### Running the Dashboard
```bash
streamlit run dashboard.py
```

### Training the Model
```bash
python main.py --mode train
```

### Quantitative Evaluation
```bash
python main.py --mode evaluate
```

---

## 📊 Qualitative Analysis
A detailed report on model behavior, including hallucinations and failure cases, can be found in `analysis_report.md`.

---

## 🎓 Academic Requirements Compliance
- [x] Application-specific dataset & splits.
- [x] PEFT Fine-tuning (LoRA).
- [x] Baseline Comparison.
- [x] Data Storage (Vector DB - ChromaDB).
- [x] Quantitative metrics (BLEU/ROUGE).
- [x] Qualitative & Error analysis.
- [x] UI Integration & Real-world applicability.
