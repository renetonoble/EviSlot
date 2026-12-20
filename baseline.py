"""Unmodified LLaVA object-presence baseline and an independent prompt check."""
import argparse
import json
import re
from collections import Counter
from importlib import metadata
from pathlib import Path

DEFAULT_MODEL = "llava-hf/llava-1.5-7b-hf"
HERE = Path(__file__).resolve().parent


def load_cases(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty JSON list of cases.")
    seen = set()
    for row in records:
        if not all(isinstance(row.get(k), str) and row[k].strip()
                   for k in ("id", "image", "question", "expected")):
            raise ValueError("Each case needs an id, image, question, and expected answer.")
        if row["id"] in seen or row["expected"] not in {"yes", "no"}:
            raise ValueError(f"Duplicate id or invalid expected answer: {row['id']}")
        seen.add(row["id"])
        if not (path.parent / row["image"]).is_file():
            raise FileNotFoundError(path.parent / row["image"])
    return records


def normalize(answer):
    """Anything other than an isolated yes/no is an invalid response."""
    match = re.fullmatch(r"\s*(yes|no)[.!]?\s*", answer, flags=re.I)
    return match[1].lower() if match else None


def instruction(question):
    return question + " Answer only yes or no."


def summarize(rows):
    correct = sum(r["prediction"] == r["expected"] for r in rows)
    return {
        "cases": len(rows), "correct": correct, "accuracy": correct / len(rows),
        "invalid": sum(r["prediction"] is None for r in rows),
        "expected_counts": dict(Counter(r["expected"] for r in rows)),
        "false_yes": sum(r["expected"] == "no" and r["prediction"] == "yes" for r in rows),
        "false_no": sum(r["expected"] == "yes" and r["prediction"] == "no" for r in rows),
    }


class Llava:
    def __init__(self, checkpoint, revision, device):
        import torch
        from transformers import AutoProcessor, LlavaForConditionalGeneration

        self.torch = torch
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else (
            "cpu" if device == "auto" else device)
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(checkpoint, revision=revision)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            checkpoint, revision=revision, torch_dtype=self.dtype,
            low_cpu_mem_usage=True).to(self.device).eval()

    def prepare(self, image, prompt):
        return self.processor(images=image, text=prompt, return_tensors="pt").to(
            self.device, self.dtype)

    def generate_ids(self, inputs):
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, do_sample=False, max_new_tokens=8)
        return output[0, inputs["input_ids"].shape[-1]:].tolist()

    def evaluate(self, image, question, parity):
        query = instruction(question)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": query}]}]
        rendered = self.processor.apply_chat_template(messages, add_generation_prompt=True,
                                                      tokenize=False)
        prepared = self.prepare(image, rendered)
        parity_status = None
        if parity:
            # Independent reference prompt for this exact 1.5 template.
            reference = self.prepare(image, f"USER: <image>\n{query} ASSISTANT:")
            if prepared.keys() != reference.keys() or not all(
                self.torch.equal(prepared[k], reference[k]) for k in prepared
            ):
                raise RuntimeError("Parity failed: processor inputs differ.")
        ids = self.generate_ids(prepared)
        if parity:
            if ids != self.generate_ids(reference):
                raise RuntimeError("Parity failed: generated token IDs differ.")
            parity_status = "match"
        return self.processor.decode(ids, skip_special_tokens=True).strip(), parity_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "pilot" / "cases.json")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main", help="Pin a checkpoint commit for comparisons.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--parity", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="No model or weights needed.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cases = load_cases(args.manifest)
    if args.validate_only:
        print(json.dumps({"valid": True, "cases": len(cases),
                          "labels": dict(Counter(c["expected"] for c in cases))}))
        return
    if args.parity and args.model != DEFAULT_MODEL:
        parser.error("--parity uses the reference template of " + DEFAULT_MODEL)
    from PIL import Image
    model = Llava(args.model, args.revision, args.device)
    rows = []
    for case in cases:
        with Image.open(args.manifest.parent / case["image"]) as source:
            answer, parity = model.evaluate(source.convert("RGB"), case["question"], args.parity)
        rows.append({**case, "raw_answer": answer, "prediction": normalize(answer), "parity": parity})
    report = {"model": args.model, "requested_revision": args.revision,
              "loaded_revision": getattr(model.model.config, "_commit_hash", None),
              "device": model.device, "dtype": str(model.dtype),
              "versions": {n: metadata.version(n) for n in ("torch", "transformers", "Pillow")},
              "summary": summarize(rows), "rows": rows}
    output = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
