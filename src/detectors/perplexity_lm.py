import torch, math
from transformers import AutoTokenizer, AutoModelForCausalLM

class PerplexityDetector:
    def __init__(self, model_name="gpt2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

    @torch.no_grad()
    def score(self, text: str) -> float:
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.model(enc["input_ids"], labels=enc["input_ids"])
        return math.exp(outputs.loss.item())

    def predict(self, text: str, threshold: float = 50.0) -> int:
        ppl = self.score(text)
        return int(ppl < threshold)  # low perplexity → likely machine
