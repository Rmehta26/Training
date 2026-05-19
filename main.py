import torch
from datasets import load_dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, TaskType, PeftModel, prepare_model_for_kbit_training
import argparse
import warnings
import evaluate
import numpy as np

# Suppress annoying warnings for cleaner output
warnings.filterwarnings("ignore")

def preprocess_function(examples, tokenizer, max_length=128):
    # Setup inputs
    inputs = [f"Enhance this prompt: {prompt}" for prompt in examples["short_prompt"]]
    model_inputs = tokenizer(inputs, max_length=max_length, padding="max_length", truncation=True)

    # Setup targets
    labels = tokenizer(examples["long_prompt"], max_length=256, padding="max_length", truncation=True)
    # Replace padding token id's of the labels by -100 so it's ignored by the loss
    labels["input_ids"] = [
        [(l if l != tokenizer.pad_token_id else -100) for l in label] for label in labels["input_ids"]
    ]

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

def fine_tune(model_name="google/flan-t5-small"):
    print(f"Loading '{model_name}' with 4-bit quantization (QLoRA)...")
    
    # QLoRA Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    # Prepare model for kbit training
    model = prepare_model_for_kbit_training(model)
    
    # PEFT Config for LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q", "v"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.SEQ_2_SEQ_LM
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    ds = load_dataset("gokaygokay/prompt-enhancer-dataset")
    
    # We will just take a small subset (e.g., 500 records) to keep CPU fine-tuning feasible
    train_dataset = ds["train"].select(range(500)) 
    test_dataset = ds["test"].select(range(50))

    print("Tokenizing data...")
    tokenized_train = train_dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True, remove_columns=["short_prompt", "long_prompt"])
    tokenized_test = test_dataset.map(lambda x: preprocess_function(x, tokenizer), batched=True, remove_columns=["short_prompt", "long_prompt"])

    training_args = Seq2SeqTrainingArguments(
        output_dir="./flan-t5-enhancer-lora",
        eval_strategy="epoch",
        learning_rate=2e-4, # Lower LR often better for QLoRA
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=1,
        predict_with_generate=True,
        fp16=True, # Use FP16 for training
        optim="paged_adamw_8bit" # Recommended for QLoRA
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        processing_class=tokenizer,
    )

    print("Starting PEFT training (QLoRA)...")
    trainer.train()
    
    print("Saving LoRA model adapter to './flan-t5-enhancer-lora/final-model'")
    trainer.save_model("./flan-t5-enhancer-lora/final-model")
    tokenizer.save_pretrained("./flan-t5-enhancer-lora/final-model")

def evaluate_model(model_name="google/flan-t5-small", adapter_path="./flan-t5-enhancer-lora/final-model"):
    print("Evaluating models (Base vs Fine-Tuned LoRA)...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    
    # QLoRA Config for evaluation
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    # Load base model with quantization
    base_model = T5ForConditionalGeneration.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    base_model.eval()
    
    ds = load_dataset("gokaygokay/prompt-enhancer-dataset")
    test_data = ds["test"].select(range(20))
    rouge = evaluate.load("rouge")
    bleu = evaluate.load("sacrebleu")
    
    base_preds, peft_preds, references = [], [], []
    
    # 1. Generate Base Model Predictions
    print("Generating baseline predictions...")
    for row in test_data:
        prompt = f"Enhance this prompt: {row['short_prompt']}"
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        
        base_out = base_model.generate(input_ids=input_ids, max_new_tokens=50, no_repeat_ngram_size=3)
        base_preds.append(tokenizer.decode(base_out[0], skip_special_tokens=True))
        references.append([row['long_prompt']])

    # 2. Load fine-tuned model and Generate PEFT Predictions
    peft_model = None
    try:
        print(f"Loading LoRA adapter from {adapter_path}...")
        peft_model = PeftModel.from_pretrained(base_model, adapter_path)
        peft_model.eval()
        
        print("Generating PEFT predictions...")
        for row in test_data:
            prompt = f"Enhance this prompt: {row['short_prompt']}"
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids
            
            peft_out = peft_model.generate(input_ids=input_ids, max_new_tokens=50, no_repeat_ngram_size=3)
            peft_preds.append(tokenizer.decode(peft_out[0], skip_special_tokens=True))
    except Exception as e:
        print(f"Could not load adapter. Evaluating only base model. Error: {e}")
        
    base_rouge = rouge.compute(predictions=base_preds, references=references)
    base_bleu = bleu.compute(predictions=base_preds, references=references)
    
    print("\n--- BASE MODEL EVALUATION ---")
    print(f"ROUGE: {base_rouge}")
    print(f"BLEU:  {base_bleu['score']}")
    
    if peft_model:
        peft_rouge = rouge.compute(predictions=peft_preds, references=references)
        peft_bleu = bleu.compute(predictions=peft_preds, references=references)
        print("\n--- FINE-TUNED MODEL (LoRA) EVALUATION ---")
        print(f"ROUGE: {peft_rouge}")
        print(f"BLEU:  {peft_bleu['score']}")

def infer(model_path="google/flan-t5-small", adapter_path=None, input_prompt="Skeleton doll sits behind window.", is_local=False):
    print(f"Loading model from '{model_path}' with QLoRA...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    model = T5ForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    if adapter_path:
        print(f"Loading LoRA adapter from '{adapter_path}'...")
        try:
            model = PeftModel.from_pretrained(model, adapter_path)
        except Exception as e:
            print(f"Adapter not found. Proceeding with base model. Error: {e}")
            
    model.eval()

    prompt = f"Enhance this prompt: {input_prompt}"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    print("Generating enhanced prompt...")
    outputs = model.generate(
        input_ids=input_ids, 
        max_new_tokens=100, 
        num_beams=4, 
        no_repeat_ngram_size=3,
        repetition_penalty=2.5,
        do_sample=True,
        top_p=0.95,
        top_k=50
    )
    enhanced_prompt = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    print("\n" + "="*50)
    print("--- Prompt Enhancer ---")
    print(f"Original: {input_prompt}")
    print(f"Enhanced: {enhanced_prompt}")
    print("="*50 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["train", "infer", "evaluate"], default="infer", help="Mode to run the script in.")
    parser.add_argument("--prompt", type=str, default="A futuristic city with flying cars.", help="Prompt to enhance (for inference mode).")
    parser.add_argument("--model-path", type=str, default="google/flan-t5-small", help="Path to local trained model or HF Hub model.")
    parser.add_argument("--adapter-path", type=str, default="./flan-t5-enhancer-lora/final-model", help="Path to LoRA adapter.")
    args = parser.parse_args()

    if args.mode == "train":
        fine_tune(args.model_path)
    elif args.mode == "evaluate":
        evaluate_model(args.model_path, args.adapter_path)
    else:
        infer(args.model_path, args.adapter_path, args.prompt)
