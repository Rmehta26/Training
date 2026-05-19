from datasets import load_dataset

try:
    print("Loading dataset...")
    ds = load_dataset("gokaygokay/prompt-enhancer-dataset")
    print("\nDataset Info:")
    print("Type:", type(ds))
    print("\nOverview:")
    print(ds)
    
    if "train" in ds:
        print("\nColumns in 'train' split:", ds["train"].column_names)
        print("\nFirst row preview:")
        print(ds["train"][0])
except Exception as e:
    print(f"Error: {e}")
