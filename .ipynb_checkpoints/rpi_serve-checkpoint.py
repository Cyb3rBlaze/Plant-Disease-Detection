import argparse
import json
import time
from pathlib import Path

import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image


class PlantDiseaseModel(nn.Module):
    def __init__(
        self,
        num_classes=15,
        backbone="mobilenet_v3_small",
        pretrained=False,
    ):
        super().__init__()

        backbone = backbone.lower()

        if backbone == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, num_classes)

        elif backbone == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v3_large(weights=weights)
            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(in_features, num_classes)

        elif backbone == "mobilenet_v3_small":
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v3_small(weights=weights)
            in_features = self.model.classifier[-1].in_features
            self.model.classifier[-1] = nn.Linear(in_features, num_classes)

        else:
            raise ValueError(
                "Invalid backbone. Choose from: "
                "'resnet18', 'mobilenet_v3_large', 'mobilenet_v3_small'"
            )

    def forward(self, x):
        return self.model(x)


def load_class_names(path):
    with open(path, "r") as f:
        class_names = json.load(f)

    if not isinstance(class_names, list):
        raise ValueError("class_names.json must contain a list of class names.")

    return class_names


def load_model(model_path, num_classes, backbone, device):
    model = PlantDiseaseModel(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=False,  # important: do not download ImageNet weights on the Pi
    )

    state_dict = torch.load(model_path, map_location=device)

    # Handles checkpoints saved from DataParallel, if that ever happens
    cleaned_state_dict = {}
    for key, value in state_dict.items():
        cleaned_key = key.replace("module.", "")
        cleaned_state_dict[cleaned_key] = value

    model.load_state_dict(cleaned_state_dict)
    model.to(device)
    model.eval()

    return model


def build_transform(image_size):
    # This matches standard ImageNet preprocessing for torchvision pretrained models.
    # If your training dataset used different transforms, change this to match them.
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def predict_frame(model, frame_rgb, transform, class_names, device, top_k=3):
    image = Image.fromarray(frame_rgb)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    top_probs, top_indices = torch.topk(probs, k=min(top_k, len(class_names)))

    results = []
    for prob, idx in zip(top_probs, top_indices):
        idx = int(idx.item())
        results.append({
            "class_index": idx,
            "class_name": class_names[idx],
            "probability": float(prob.item()),
        })

    return results


class OpenCVCamera:
    def __init__(self, camera_index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {camera_index}. "
                "Try --camera-index 1 or check camera permissions."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def read_rgb(self):
        ok, frame_bgr = self.cap.read()
        if not ok:
            return None, None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return frame_rgb, frame_bgr

    def release(self):
        self.cap.release()


class PiCamera2Camera:
    def __init__(self, width=640, height=480):
        from picamera2 import Picamera2

        self.picam2 = Picamera2()
        config = self.picam2.create_preview_configuration(
            main={"size": (width, height), "format": "RGB888"}
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(1.0)

    def read_rgb(self):
        frame_rgb = self.picam2.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        return frame_rgb, frame_bgr

    def release(self):
        self.picam2.stop()


def draw_predictions(frame_bgr, results, fps=None):
    if not results:
        return frame_bgr

    best = results[0]
    label = f"{best['class_name']} ({best['probability'] * 100:.1f}%)"

    cv2.rectangle(frame_bgr, (0, 0), (frame_bgr.shape[1], 95), (0, 0, 0), -1)
    cv2.putText(
        frame_bgr,
        label,
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    y = 65
    for result in results[1:]:
        text = f"{result['class_name']}: {result['probability'] * 100:.1f}%"
        cv2.putText(
            frame_bgr,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        y += 25

    if fps is not None:
        cv2.putText(
            frame_bgr,
            f"FPS: {fps:.1f}",
            (10, frame_bgr.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return frame_bgr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best_plant_disease_mobilenet.pth")
    parser.add_argument("--classes", default="class_names.json")
    parser.add_argument(
        "--backbone",
        default="mobilenet_v3_small",
        choices=["mobilenet_v3_small", "mobilenet_v3_large", "resnet18"],
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--camera", default="opencv", choices=["opencv", "picamera2"])
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--print-every", type=float, default=1.0)
    args = parser.parse_args()

    model_path = Path(args.model)
    classes_path = Path(args.classes)

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not classes_path.exists():
        raise FileNotFoundError(f"Class names file not found: {classes_path}")

    torch.set_num_threads(args.cpu_threads)

    device = torch.device("cpu")

    class_names = load_class_names(classes_path)
    transform = build_transform(args.image_size)

    model = load_model(
        model_path=model_path,
        num_classes=len(class_names),
        backbone=args.backbone,
        device=device,
    )

    if args.camera == "picamera2":
        camera = PiCamera2Camera(width=args.width, height=args.height)
    else:
        camera = OpenCVCamera(
            camera_index=args.camera_index,
            width=args.width,
            height=args.height,
        )

    print("Model loaded.")
    print(f"Classes: {len(class_names)}")
    print("Press 'q' in the display window to quit.")
    print()

    last_print_time = 0.0
    last_time = time.time()
    fps = None

    try:
        while True:
            frame_rgb, frame_bgr = camera.read_rgb()

            if frame_rgb is None:
                print("Failed to read frame from camera.")
                continue

            now = time.time()
            dt = now - last_time
            last_time = now

            if dt > 0:
                fps = 1.0 / dt

            results = predict_frame(
                model=model,
                frame_rgb=frame_rgb,
                transform=transform,
                class_names=class_names,
                device=device,
                top_k=args.top_k,
            )

            if now - last_print_time >= args.print_every:
                last_print_time = now
                best = results[0]
                print(
                    f"{best['class_name']} | "
                    f"{best['probability'] * 100:.2f}%"
                )

            if args.display:
                frame_bgr = draw_predictions(frame_bgr, results, fps=fps)
                cv2.imshow("Plant Disease Classifier", frame_bgr)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except KeyboardInterrupt:
        print("\nStopped.")

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()