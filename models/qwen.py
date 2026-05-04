from typing import Optional
from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)
from models.base import BaseVLM
from vllm import LLM


class Qwen3VL2BThinkingTransformers(BaseVLM):
    def load(self) -> None:
        self.processor = AutoProcessor.from_pretrained(self.model_id, padding_side='left')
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
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image",
                     "image": image},
                    {"type": "text", "text": prompt}
                ]
            },
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **kwargs
            )

        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]

        return output_text

    def batch_inference(
            self,
            images: list,
            prompts: list,
            max_new_tokens: int = 100,
            **kwargs
    ) -> list:
        batch_messages = []
        for image, prompt in zip(images, prompts):
            batch_messages.append([
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ])

        inputs = self.processor.apply_chat_template(
            batch_messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True
        ).to(self.device)

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **kwargs
            )

        outputs = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )

        return outputs


class Qwen3VL2BThinkingvLLm(BaseVLM):
    def load(self) -> None:
        self.model = LLM(model=self.model_id,
                         mm_encoder_tp_mode="data",
                         enable_expert_parallel=True,
                         tensor_parallel_size=torch.cuda.device_count(),
                         seed=0,
                         quantization=self.quantization
                         )
        self.implementation_type = "vllm"
        self.processor = AutoProcessor.from_pretrained(self.model_id, padding_side='left',use_fast=True)

    def inference(
            self,
            image: Image.Image,
            prompt: str,
            max_new_tokens: int = 100,
            **kwargs
    ) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image",
                     "image": image},
                    {"type": "text", "text": prompt}
                ]
            },
        ]

        input = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        output_text = self.model.generate({
            "prompt": input,
            "multi_modal_data": {"image": image}
        })

        return output_text.outputs[0].text

    def batch_inference(
            self,
            images: list,
            prompts: list,
            max_new_tokens: int = 100,
            **kwargs
    ) -> list:
        batch_messages = []
        for image, prompt in zip(images, prompts):
            message = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]

            prompt  = self.processor.apply_chat_template(
                message,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)

            batch_messages.append(
                {
                    "prompt": prompt,
                    "multi_modal_data": {"image": image}
                }
            )

        output_text = self.model.generate(batch_messages)

        return [output.outputs[0].text for output in output_text]
