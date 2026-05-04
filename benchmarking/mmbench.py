from tqdm import tqdm
import re

from benchmarking.base import BaseBenchmark, BenchmarkResult


class MMBenchBenchmark(BaseBenchmark):

    def __init__(self, config: dict):
        super().__init__("mmbench", config)
        self.max_new_tokens = config.get("max_new_tokens", 512)
        self.circular_eval = config.get("circular_eval", False)
        self.full = False

    def run(self, model, dataset) -> BenchmarkResult:
        print(f"\n{'=' * 60}")
        print(f"MMBench on {model.model_id}")
        print(f"{'=' * 60}")

        results = []
        for i in tqdm((range(len(dataset))) if self.full else range(20)):
            image, question, options, answer = dataset.get_sample(i)
            
            if self.circular_eval:
                is_correct = self.run_circular_eval(model, image, question, options, answer)
                results.append({"is_correct": is_correct})
            else:
                prompt = self.format_prompt(question, options)
                output = model.inference(image, prompt, max_new_tokens=self.max_new_tokens)
                results.append({
                    "output": output,
                    "answer": answer,
                    "options": options
                })

        metrics = self.calculate_metrics(results)
        self.print_summary(metrics)

        return BenchmarkResult(
            benchmark_name=self.name,
            model_name=model.model_id,
            model_implementation=model.implementation_type,
            metrics=metrics,
            metadata={
                "max_new_tokens": self.max_new_tokens,
                "circular_eval": self.circular_eval,
            }
        )

    def run_circular_eval(self, model, image, question, options, answer) -> bool:
        for i in range(len(options)):
            original_answer_index = ord(answer) - ord('A')

            shifted_options = options[i:] + options[:i]
            shifted_answer_index = (original_answer_index - i + len(options)) % len(options)
            shifted_answer = shifted_options[shifted_answer_index]
            
            prompt = self.format_prompt(question, shifted_options)
            output = model.inference(image, prompt, max_new_tokens=self.max_new_tokens)
            
            if not self.is_correct(output, shifted_answer, shifted_options):
                return False
        return True

    def format_prompt(self, question, options) -> str:
        option_labels = [chr(ord('A') + i) for i in range(len(options))]
        formatted_options = [f"{label}. {option}" for label, option in zip(option_labels, options)]
        return f"Question: {question} {' '.join(formatted_options)} Please select the correct answer from the options above."

    def calculate_metrics(self, results: list) -> dict:
        if self.circular_eval:
            correct = sum(result["is_correct"] for result in results)
        else:
            correct = 0
            for result in results:
                if self.is_correct(result['output'], result['answer'], result['options']):
                    correct += 1
        
        accuracy = correct / len(results)
        return {"accuracy": accuracy}

    def is_correct(self, output, answer, options) -> bool:
        output = output.strip()
        answer_label = chr(ord('A') + options.index(answer))

        if answer in output or answer_label in output:
            return True
        
        patterns = [
            rf"answer\s*is\s*[:\s]*\s*{re.escape(answer_label)}",
            rf"answer\s*is\s*[:\s]*\s*{re.escape(answer)}",
            rf"correct\s*answer\s*is\s*[:\s]*\s*{re.escape(answer_label)}",
            rf"correct\s*answer\s*is\s*[:\s]*\s*{re.escape(answer)}",
        ]
        for pattern in patterns:
            if re.search(pattern, output, re.IGNORECASE):
                return True

        return False

    def print_summary(self, metrics: dict) -> None:
        print(f"\n{'=' * 60}")
        print("MMBench Results")
        print(f"{'=' * 60}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"{'=' * 60}\n")
