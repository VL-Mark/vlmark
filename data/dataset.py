from typing import List, Tuple
from PIL import Image
import requests
from io import BytesIO
import random
import pandas as pd
import base64


class BenchmarkDataset:

    def __init__(self, data_source: str = "coco"):
        self.data_source = data_source
        self.test_images = []
        self.test_prompts = [
            "Describe this image in detail.",
            "What is happening in this image?",
            "What objects can you see?",
            "Provide a brief caption for this image.",
        ]

    def load(self, num_samples: int = 50) -> None:
        if self.data_source == "coco":
            self._load_coco_samples(num_samples)
        else:
            raise ValueError(f"Unavailable data source: {self.data_source}")

    def _load_coco_samples(self, num_samples: int) -> None:
        print(f"Loading images (max {min(10,num_samples)}) from COCO ")

        image_ids = [
            "000000039769", "000000397133", "000000037777",
            "000000252219", "000000087038", "000000174482",
            "000000403385", "000000006818", "000000480985",
            "000000458054",
        ]

        base_url = "http://images.cocodataset.org/val2017/"

        for img_id in image_ids[:min(num_samples, len(image_ids))]:
            try:
                url = f"{base_url}{img_id}.jpg"
                response = requests.get(url, timeout=10)
                image = Image.open(BytesIO(response.content))
                self.test_images.append(image)
            except Exception as e:
                print(f"Image loading failed for {img_id}: {e}")

        print(f" Images loaded ({len(self.test_images)}) ")

    def get_samples(self, num_samples: int) -> List[Tuple[Image.Image, str]]:
        if not self.test_images:
            raise ValueError("Dataset not loaded")

        samples = []
        for _ in range(num_samples):
            image = random.choice(self.test_images)
            prompt = random.choice(self.test_prompts)
            samples.append((image, prompt))

        return samples

    def __len__(self) -> int:
        return len(self.test_images)


class MMBenchDataset:
    def __init__(self, data_source: str):
        self.data_source = data_source
        self.df = None

    def load(self) -> None:
        self.df = pd.read_csv(self.data_source, sep="\t")

    def get_sample(self, index: int) -> Tuple[Image.Image, str, List[str], str]:
        if self.df is None:
            raise ValueError("Dataset not loaded")

        row = self.df.iloc[index]
        question = row['question']
        
        options = [row['A'], row['B']]
        if 'C' in row and not pd.isna(row['C']):
            options.append(row['C'])
        if 'D' in row and not pd.isna(row['D']):
            options.append(row['D'])

        answer = row['answer']
        image = Image.open(BytesIO(base64.b64decode(row['image'])))

        return image, question, options, answer

    def __len__(self) -> int:
        return len(self.df) if self.df is not None else 0
