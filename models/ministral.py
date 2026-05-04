from typing import Optional
from PIL import Image
import torch
from transformers import (
    AutoProcessor,
    Mistral3ForConditionalGeneration
)
from models.base import BaseVLM
from vllm import LLM


class Ministral3Reasoning14BTransformers(BaseVLM):
    def load(self) -> None:
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Mistral3ForConditionalGeneration.from_pretrained(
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
                    {
                        "type": "text",
                        "text": prompt,
                    },
                    {"type": "image", "image": image},
                ],
            },
        ]


        model_inputs = self.processor.apply_chat_template(messages,return_dict=True, return_tensors="pt")
        model_inputs["input_ids"] = model_inputs["input_ids"].to(device=self.device)
        model_inputs["pixel_values"] = model_inputs["pixel_values"].to(dtype=torch.bfloat16, device=self.device)

        image_sizes = [model_inputs["pixel_values"].shape[-2:]]


        with torch.inference_mode():
            generation = self.model.generate(**model_inputs, max_new_tokens=max_new_tokens, image_sizes=image_sizes)[0]
            decoded = self.processor.decode(generation[len(model_inputs["input_ids"][0]):])

            return decoded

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
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {"type": "image", "image": image},
                    ],
                }
            ])

        model_inputs = self.processor.apply_chat_template(
            batch_messages,
            return_dict=True,
            return_tensors="pt",
            padding=True
        )

        model_inputs["input_ids"] = model_inputs["input_ids"].to(device=self.device)
        model_inputs["pixel_values"] = model_inputs["pixel_values"].to(dtype=torch.bfloat16, device=self.device)

        image_sizes = [img.shape[-2:] for img in model_inputs["pixel_values"]]
        input_lens = [i.shape[-1] for i in model_inputs["input_ids"]]

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                image_sizes=image_sizes,
                do_sample=False,
                **kwargs
            )

        outputs_sliced = []
        for i, gen_ids in enumerate(generated_ids):
            outputs_sliced.append(gen_ids[input_lens[i]:])

        outputs = self.processor.batch_decode(
            outputs_sliced,
            skip_special_tokens=True
        )

        return outputs


class Ministral3Reasoning14BvLLM(BaseVLM):
    def load(self) -> None:
        self.model = LLM(model=self.model_id,
                         tensor_parallel_size=torch.cuda.device_count(),
                         seed=0,
                         gpu_memory_utilization=0.8,
                         trust_remote_code=True,
                         quantization=self.quantization
                         )
        self.implementation_type = "vllm"
        self.processor = AutoProcessor.from_pretrained(self.model_id, padding_side='left', use_fast=True)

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
                    {"type": "text", "text": prompt},
                    {"type": "image", "image": image}
                ]
            }
        ]
        
        prompt_text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False
        )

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
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image}
                    ]
                }
            ]
            prompt_text = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False
            )
            
            requests.append({
                "prompt": prompt_text,
                "multi_modal_data": {"image": image}
            })

        outputs = self.model.generate(requests)

        return [output.outputs[0].text for output in outputs]
