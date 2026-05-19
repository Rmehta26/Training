import chromadb
import uuid
from chromadb.config import Settings
import datetime

class PromptDB:
    def __init__(self, persist_directory="./chroma_db"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        # Create or get collection
        self.collection = self.client.get_or_create_collection(name="prompt_history")

    def add_record(self, original_prompt, base_enhanced, peft_enhanced, feedback="none"):
        doc_id = str(uuid.uuid4())
        
        # We store original prompt as document so we can search semantically
        # Metadata will contain the generated outputs and feedback
        self.collection.add(
            documents=[original_prompt],
            metadatas=[{
                "base_enhanced": base_enhanced,
                "peft_enhanced": peft_enhanced,
                "feedback": feedback,
                "timestamp": str(datetime.datetime.now())
            }],
            ids=[doc_id]
        )
        return doc_id

    def update_feedback(self, doc_id, feedback):
        # We need to retrieve existing document to update its metadata
        result = self.collection.get(ids=[doc_id])
        if result and result["metadatas"]:
            metadata = result["metadatas"][0]
            metadata["feedback"] = feedback
            self.collection.update(
                ids=[doc_id],
                metadatas=[metadata]
            )

    def get_recent_records(self, limit=10):
        # ChromaDB doesn't have a direct "sort by time" if timestamp is a string, 
        # but we can get all and sort in Python or just return the last inserted.
        # For small demo, let's just get everything and sort
        results = self.collection.get()
        if not results or not results["ids"]:
            return []
        
        records = []
        for i in range(len(results["ids"])):
            records.append({
                "id": results["ids"][i],
                "original": results["documents"][i],
                "base_enhanced": results["metadatas"][i]["base_enhanced"],
                "peft_enhanced": results["metadatas"][i]["peft_enhanced"],
                "feedback": results["metadatas"][i].get("feedback", "none"),
                "timestamp": results["metadatas"][i]["timestamp"]
            })
            
        # Sort by timestamp descending
        records.sort(key=lambda x: x["timestamp"], reverse=True)
        return records[:limit]

    def get_failure_cases(self):
        results = self.collection.get(where={"feedback": "down"})
        
        records = []
        if results and results["ids"]:
             for i in range(len(results["ids"])):
                records.append({
                    "id": results["ids"][i],
                    "original": results["documents"][i],
                    "base_enhanced": results["metadatas"][i]["base_enhanced"],
                    "peft_enhanced": results["metadatas"][i]["peft_enhanced"],
                    "timestamp": results["metadatas"][i]["timestamp"]
                })
        return records
