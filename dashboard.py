import streamlit as st
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel
from database import PromptDB
import os

st.set_page_config(
    page_title="PromptCraft | PEFT Prompt Enhancer",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a more premium feel
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        color: white !important;
    }
    /* Ensure the metric labels and values are white */
    [data-testid="stMetricValue"] {
        color: #00ffcc !important;
    }
    [data-testid="stMetricLabel"] {
        color: #ffffff !important;
    }
    .stAlert {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize ChromaDB
@st.cache_resource
def get_db():
    return PromptDB()

db = get_db()

@st.cache_resource
def load_models():
    model_name = "google/flan-t5-small"
    adapter_path = "./flan-t5-enhancer-lora/final-model"
    
    try:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        tokenizer = T5Tokenizer.from_pretrained(model_name)
        # Load a CLEAN base model for baseline comparison (Quantized)
        base_model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )
        base_model.eval()
        
        # Load a SECOND instance to apply the LoRA adapter to (Quantized)
        peft_base = T5ForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto"
        )
        peft_model = None
        if os.path.exists(adapter_path):
            try:
                peft_model = PeftModel.from_pretrained(peft_base, adapter_path)
                peft_model.eval()
            except Exception as e:
                st.warning(f"LoRA adapter found but could not be loaded. Error: {e}")
        
        return tokenizer, base_model, peft_model
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

tokenizer, base_model, peft_model = load_models()

def generate_text(model, text):
    if tokenizer is None or model is None:
        return "Error: Model not loaded."
    prompt = f"Enhance this prompt: {text}"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    
    # Enhanced generation parameters for higher quality and less repetition
    outputs = model.generate(
        input_ids=input_ids, 
        max_new_tokens=100, 
        num_beams=4,
        no_repeat_ngram_size=3,
        repetition_penalty=2.5,  # Prevents repeating the same concepts
        do_sample=True,          # Enable sampling for more natural language
        top_p=0.95,              # Nucleus sampling
        top_k=50,                # Limits vocabulary to top 50 choices
        early_stopping=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Sidebar Navigation
st.sidebar.title("🛠️ Project Info")
st.sidebar.markdown("""
### **PromptCraft**
*A PEFT-driven Prompt Enhancement Tool*

**Student Project Context:**
- **Course:** Generative AI
- **Theme:** Parameter-Efficient Fine-Tuning (PEFT)

---
**Core Stack:**
- **Model:** Flan-T5-Small
- **PEFT:** QLoRA (r=16)
- **DB:** ChromaDB (Vector Storage)
- **UI:** Streamlit
""")

if st.sidebar.button("🗑️ Clear Cache"):
    st.cache_resource.clear()
    st.rerun()

# Main UI
st.title("🚀 PromptCraft: Prompt Enhancement with PEFT")
st.markdown("---")

tabs = st.tabs(["✨ Enhance Prompt", "📜 History & Qualitative Analysis", "📐 Project Methodology & Metrics"])

with tabs[0]:
    col_input, col_info = st.columns([2, 1])
    
    with col_input:
        st.header("Input Prompt")
        user_prompt = st.text_area("Enter a short, vague prompt (e.g., 'a cat in a hat'):", height=100)
        
        if st.button("✨ Craft Enhanced Prompt", type="primary"):
            if not user_prompt.strip():
                st.error("Please enter a prompt.")
            else:
                with st.spinner("Processing through Transformer layers..."):
                    base_output = generate_text(base_model, user_prompt)
                    
                    peft_output = "Model not fine-tuned yet. Please run training mode."
                    if peft_model:
                        peft_output = generate_text(peft_model, user_prompt)
                    
                    # Save to DB
                    doc_id = db.add_record(user_prompt, base_output, peft_output)
                    st.session_state["last_doc_id"] = doc_id
                    
                    st.markdown("### Comparison Results")
                    c1, c2 = st.columns(2)
                    with c1:
                        st.subheader("📢 Base Model (Pre-trained)")
                        st.info(base_output if base_output else "No output generated.")
                    
                    with c2:
                        st.subheader("🎯 QLoRA Model (Fine-tuned)")
                        if peft_model:
                            st.success(peft_output)
                        else:
                            st.warning(peft_output)
    
    with col_info:
        st.header("Feedback Loop")
        if "last_doc_id" in st.session_state:
            st.write("Evaluate the performance improvement:")
            col_up, col_down = st.columns(2)
            with col_up:
                if st.button("👍 High Quality"):
                    db.update_feedback(st.session_state["last_doc_id"], "up")
                    st.toast("Success recorded in ChromaDB!")
            with col_down:
                if st.button("👎 Hallucination"):
                    db.update_feedback(st.session_state["last_doc_id"], "down")
                    st.toast("Failure case logged for analysis.")
        else:
            st.write("Generate a prompt to provide feedback.")

with tabs[1]:
    st.header("Semantic Memory (ChromaDB History)")
    records = db.get_recent_records(limit=20)
    
    if not records:
        st.info("ChromaDB is currently empty. Start by enhancing some prompts!")
    else:
        for r in records:
            feedback_icon = "⭐" if r["feedback"] == "up" else "⚠️" if r["feedback"] == "down" else "⏳"
            with st.expander(f"{feedback_icon} Prompt: {r['original'][:50]}..."):
                st.write(f"**Timestamp:** {r['timestamp']}")
                st.write("**Base Output:**", r["base_enhanced"])
                st.write("**PEFT Output:**", r["peft_enhanced"])
                st.write(f"**Feedback:** {r['feedback'].upper()}")

with tabs[2]:
    st.header("Project Architecture & Performance Metrics")
    
    st.markdown("""
    ### 🏗️ Methodology
    The project follows the standard LLM fine-tuning lifecycle:
    1.  **Dataset Selection:** We utilize the `prompt-enhancer-dataset` containing 16k+ pairs of short/long prompts.
    2.  **PEFT Implementation:** Quantized Low-Rank Adaptation (QLoRA) was chosen to minimize the memory footprint.
    3.  **Training:** The model is trained on a CPU-efficient subset to demonstrate adaptability.
    4.  **Storage:** ChromaDB acts as our vector store for historical logging and semantic analysis.
    """)
    
    st.divider()
    
    st.subheader("📊 Quantitative Results")
    m1, m2, m3 = st.columns(3)
    # Verified metrics from the final evaluation run
    m1.metric("QLoRA Trainable Params", "0.88%")
    m2.metric("BLEU Score Delta", "+0.73")
    m3.metric("ROUGE-L Score Delta", "+0.07")
    
    st.caption("Note: Metrics based on evaluation split comparison (20 samples) between Base and LoRA models.")
    
    st.divider()
    
    st.subheader("🔬 Qualitative Analysis Observations")
    st.markdown("""
    - **Baseline Issues:** Base Flan-T5 often repeats the input or generates short, non-descriptive sentences.
    - **Fine-tuning Success:** The QLoRA model consistently adds descriptive adjectives (lighting, texture, style).
    - **Failure Cases:** Occasional hallucinations of unrelated objects (logged in History tab).
    """)

