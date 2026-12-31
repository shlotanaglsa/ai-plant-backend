import json
import math
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_CD = BASE_DIR / "models" / "mobilenetv2_plant.pth"
TOMATO_MODELS_CD = BASE_DIR / "models" / "best_plant_model.pth"

MIN_CONFIDENCE = float(os.getenv("PLANT_MIN_CONFIDENCE", "65.0"))  # %
MAX_ENTROPY_RATIO = float(os.getenv("PLANT_MAX_ENTROPY_RATIO", "0.65"))  # 0..1
MIN_PLANT_COLOR_RATIO = float(os.getenv("PLANT_MIN_COLOR_RATIO", "0.12"))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

state_dict = torch.load(MODELS_CD, map_location=device, weights_only=True)
num_classes = 38

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(1280, num_classes),
)
model.load_state_dict(state_dict)
model.to(device)
model.eval()

tomato_ckpt = torch.load(TOMATO_MODELS_CD, map_location=device, weights_only=True)
tomato_class_name = tomato_ckpt["class_names"]
tomato_image_size = tomato_ckpt.get("image_size", 224)
tomato_state = (
    tomato_ckpt["model_state_dict"]
    if isinstance(tomato_ckpt, dict) and "model_state_dict" in tomato_ckpt
    else tomato_ckpt
)

ckpt_num_classes = tomato_state["classifier.3.weight"].shape[0]
if ckpt_num_classes != len(tomato_class_name):
    raise ValueError(
        f"Mismatch: checkpoint has {ckpt_num_classes} classes, "
        f"but class_names has {len(tomato_class_name)}"
    )

# ใช้ให้ตรงกับสถาปัตยกรรมที่เทรนจริง (small หรือ large)
tomato_model = models.mobilenet_v3_small(weights=None)
in_features = tomato_model.classifier[-1].in_features
tomato_model.classifier[-1] = nn.Linear(in_features, ckpt_num_classes)
tomato_model.load_state_dict(tomato_state)
tomato_model.to(device)
tomato_model.eval()


with open(BASE_DIR / "models" / "class_names.json", "r", encoding="utf-8") as f:
    class_name = json.load(f)

assert len(class_name) == 38, "Class names must contain 38 classes"

IMAGE_SIZE = 224
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

tomato_transform = transforms.Compose([
    transforms.Resize((tomato_image_size, tomato_image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@app.get("/")
def home():
    return {"message": "API Pass!"}


def run_cls(cls_model: nn.Module, tensor: torch.Tensor, labels: list[str]) -> dict:
    with torch.no_grad():
        output = cls_model(tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, dim=1)

        probs_np = probabilities.squeeze(0).detach().cpu().numpy()
        entropy = -float(np.sum(probs_np * np.log(np.clip(probs_np, 1e-12, 1.0))))
        max_entropy = math.log(len(labels)) if len(labels) > 1 else 1.0
        entropy_ratio = entropy / max_entropy

    return {
        "disease": labels[predicted.item()],
        "confidence": round(confidence.item() * 100, 2),
        "entropy_ratio": round(entropy_ratio, 4),
    }


def estimate_plant_color_ratio(image: Image.Image) -> float:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    green_mask = (g > r + 10) & (g > b + 5) & (g > 40)
    total_pixels = rgb.shape[0] * rgb.shape[1]
    return float(np.count_nonzero(green_mask) / total_pixels) if total_pixels else 0.0


def check_is_plant(
    image: Image.Image,
    main_pred: dict,
    tomato_pred: dict,
    plant_type: str,
) -> dict:
    color_ratio = estimate_plant_color_ratio(image)
    active_pred = tomato_pred if plant_type.lower() == "tomato" else main_pred
    best_conf = max(main_pred["confidence"], tomato_pred["confidence"])
    active_entropy = active_pred["entropy_ratio"]

    reasons = []
    if best_conf < MIN_CONFIDENCE:
        reasons.append("low_confidence")
    if active_entropy > MAX_ENTROPY_RATIO:
        reasons.append("high_entropy")
    if color_ratio < MIN_PLANT_COLOR_RATIO and best_conf < 90.0:
        reasons.append("low_plant_color_ratio")

    return {
        "is_plant": len(reasons) == 0,
        "reasons": reasons,
        "plant_color_ratio": round(color_ratio, 4),
        "thresholds": {
            "min_confidence": MIN_CONFIDENCE,
            "max_entropy_ratio": MAX_ENTROPY_RATIO,
            "min_plant_color_ratio": MIN_PLANT_COLOR_RATIO,
        },
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    plant_type: str = Form("auto"),
):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        return {"error": "image Error"}

    try:
        image_bytes = await file.read()
        img_raw = Image.open(BytesIO(image_bytes)).convert("RGB")

        img_main = transform(img_raw).unsqueeze(0).to(device)
        img_tomato = tomato_transform(img_raw).unsqueeze(0).to(device)

        main_pred = run_cls(model, img_main, class_name)
        tomato_pred = run_cls(tomato_model, img_tomato, tomato_class_name)

        main_pred["model_used"] = "mobilenetv2_plant.pth"
        tomato_pred["model_used"] = "best_plant_model.pth"

        plant_check = check_is_plant(img_raw, main_pred, tomato_pred, plant_type)
        if not plant_check["is_plant"]:
            return {
                "is_plant": False,
                "message": "ภาพที่ส่งเข้ามาไม่ใช่พืชหรือไม่ชัดเจน กรุณาถ่ายภาพใบหรือส่วนของพืชให้ชัดขึ้น",
                "plant_check": plant_check,
                "comparison": {
                    "main_model": main_pred,
                    "tomato_model": tomato_pred,
                },
            }

        if plant_type.lower() == "tomato" or "tomato" in main_pred["disease"].lower():
            recommended = tomato_pred
        else:
            recommended = main_pred

        return {
            "is_plant": True,
            "disease": recommended["disease"],
            "confidence": recommended["confidence"],
            "model_used": recommended["model_used"],
            "plant_check": plant_check,
            "comparison": {
                "main_model": main_pred,
                "tomato_model": tomato_pred,
                "is_same_disease": main_pred["disease"] == tomato_pred["disease"],
                "confidence_diff": round(tomato_pred["confidence"] - main_pred["confidence"], 2),
            },
        }

    except Exception as e:
        return {"error": str(e)}
