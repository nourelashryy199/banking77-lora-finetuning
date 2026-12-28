
import json
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


class BankingIntentClassifier:

    def __init__(self, adapter_path, config_path=None):

        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[1]
                / "configs"
                / "experiment_config.json"
            )

        with open(config_path, "r") as f:
            self.config = json.load(f)

        self.label_names = self.config["label_names"]
        self.system_prompt = self.config["system_prompt"]

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(adapter_path)
        )

        base_model = AutoModelForCausalLM.from_pretrained(
            self.config["model_name"],
            dtype=torch.float32
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            str(adapter_path),
            is_trainable=False
        )

        self.model.eval()
        self.model.config.use_cache = True

        self.max_new_tokens = max(
            len(self.tokenizer.encode(
                label, add_special_tokens=False
            ))
            for label in self.label_names
        ) + 4

    @torch.inference_mode()
    def predict(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                "Please provide a non-empty customer enquiry."
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        inputs = inputs.to(next(self.model.parameters()).device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id
        )

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0, input_length:]

        prediction = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        if prediction not in self.label_names:
            raise RuntimeError(
                f"Model returned an invalid category: {prediction!r}"
            )

        return prediction


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Classify banking customer enquiries."
    )

    parser.add_argument("--adapter", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("text")

    args = parser.parse_args()

    classifier = BankingIntentClassifier(
        adapter_path=args.adapter,
        config_path=args.config
    )

    print(classifier.predict(args.text))
