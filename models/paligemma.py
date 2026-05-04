from typing import Optional
from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)
from models.base import BaseVLM
from vllm import LLM


class Paligemma2PT3BTransformers(BaseVLM):
    def load(self) -> None:
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            padding_side='left',
            use_fast=True)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id,
            dtype=self.dtype,
            device_map="auto"
        )
        self.implementation_type = "transformers"
        self.model.eval()

    def inference(
            self,
            image: Image.Image,
            prompt: str,
            max_new_tokens: int = 100,
            **kwargs
    ) -> str:
        model_inputs = self.processor(text="<image>" + prompt, images=image, return_tensors="pt").to(self.dtype).to(
            self.device)
        input_len = model_inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = self.model.generate(**model_inputs, max_new_tokens=max_new_tokens, do_sample=False)
            generation = generation[0][input_len:]
            decoded = self.processor.decode(generation, skip_special_tokens=True)

            return decoded

    def batch_inference(
            self,
            images: list,
            prompts: list,
            max_new_tokens: int = 100,
            **kwargs
    ) -> list:
        model_inputs = self.processor(text=["<image>" + prompt for prompt in prompts], images=images, padding=True,
                                      return_tensors="pt").to(self.dtype).to(self.device)
        input_lens = [i.shape[-1] for i in model_inputs["input_ids"]]

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **kwargs
            )

        outputs_sliced = []
        for i, gen_ids in enumerate(generated_ids):
            outputs_sliced.append(gen_ids[input_lens[i]:])

        outputs = self.processor.batch_decode(outputs_sliced, skip_special_tokens=True)

        return outputs


class Paligemma2PT3BvLLM(BaseVLM):
    def load(self) -> None:
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            padding_side='left',
            use_fast=True)
        self.model = LLM(model=self.model_id,
                         tensor_parallel_size=torch.cuda.device_count(),
                         seed=0,
                         gpu_memory_utilization=0.8,
                         quantization=self.quantization
        )
        self.implementation_type = "vllm"

    def inference(
            self,
            image: Image.Image,
            prompt: str,
            max_new_tokens: int = 100,
            **kwargs
    ) -> str:
        prompt_text = '<image> '+ prompt

        output = self.model.generate({
            "prompt": prompt_text,
            "multi_modal_data": {"image": image}
        })

        return output[0].outputs[0].text

    def batch_inference(
            self,
            images: list,
            prompts: list,
            max_new_tokens: int = 100,
            **kwargs
    ) -> list:
        requests = []
        for image, prompt in zip(images, prompts):
            requests.append({
                "prompt": "<image>" + prompt,
                "multi_modal_data": {"image": image}
            })

        outputs = self.model.generate(requests)

        return [output.outputs[0].text for output in outputs]
