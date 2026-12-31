
import torch

path = "backend/models/mobilenetv2_plant.pth"

checkpoint = torch.load(
    path,
    map_location="cpu",
    weights_only=True
)
for key, value in checkpoint.items():
    if key.startswith("classifier"):
        print(key, value.shape)

print("\n=== NUMBER OF CLASSES ===")

weight = checkpoint["classifier.1.1.weight"]

print("Number of classes:", weight.shape[0])
print("Input features:", weight.shape[1])