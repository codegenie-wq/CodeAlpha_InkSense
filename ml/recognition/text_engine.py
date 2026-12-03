import torch
from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)


class TextRecognitionEngine:

    MODEL_ID = "microsoft/trocr-small-handwritten"

    def __init__(self):
        self.processor = TrOCRProcessor.from_pretrained(
            self.MODEL_ID
        )

        self.model = VisionEncoderDecoderModel.from_pretrained(
            self.MODEL_ID
        ).to("cpu")

        self.model.eval()

    @torch.inference_mode()
    def predict(self, image):

        image = image.convert("RGB")

        pixels = self.processor(
            images=image,
            return_tensors="pt"
        ).pixel_values

        ids = self.model.generate(
            pixels,
            max_new_tokens=128,
            num_beams=2
        )

        return self.processor.batch_decode(
            ids,
            skip_special_tokens=True
        )[0]


if __name__ == "__main__":
    engine = TextRecognitionEngine()
    print("TrOCR loaded successfully")