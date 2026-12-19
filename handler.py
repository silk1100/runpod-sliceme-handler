import runpod
from ultralytics import YOLO
import boto3
import base64
import os
import torch
from pathlib import Path
from PIL import Image
import io

# Override MODEL_LOCAL_PATH to test other weights locally.
MODEL_LOCAL_PATH = Path(os.environ.get("MODEL_LOCAL_PATH", "models/best.pt"))


def download_model_from_s3():
    """Download model from S3 if not already present"""
    if MODEL_LOCAL_PATH.exists():
        print(f"Model already exists at {MODEL_LOCAL_PATH}, skipping download.")
        return

    # bucket = os.environ.get("AWS_S3_BUCKET")
    # model_key = os.environ.get("AWS_S3_MODELKEY")
    # aws_key = os.environ.get("AWS_S3_KEY")
    # aws_secret = os.environ.get("AWS_S3_SECRET")
    # aws_region = os.environ.get("AWS_REGION", "us-east-1")

    r2_account_id = os.environ.get("R2_ACCOUNT_ID")
    r2_access_id = os.environ.get("R2_ACCESS_ID")
    r2_secret = os.environ.get("R2_SECRET")
    model_key = os.environ.get("R2_MODELKEY")
    bucket = os.environ.get("R2_BUCKET")

    if not all([bucket, model_key, r2_secret, r2_access_id, r2_account_id]):
        raise ValueError(
            "Missing required environment variables: "
            "R2_ACCOUNT_ID, R2_ACCESS_ID, R2_SECRET, R2_BUCKET, R2_MODELKEY"
        )

    os.makedirs(MODEL_LOCAL_PATH.parent, exist_ok=True)

    # s3 = boto3.client(
    #     "s3",
    #     aws_access_key_id=aws_key,
    #     aws_secret_access_key=aws_secret,
    #     region_name=aws_region
    # )
    s3 = boto3.client(
        "s3",
        endpoint_url=f"https://{r2_account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=r2_access_id,
        aws_secret_access_key=r2_secret,
    )

    print(f"Downloading model from s3://{bucket}/{model_key} -> {MODEL_LOCAL_PATH}")
    s3.download_file(bucket, model_key, str(MODEL_LOCAL_PATH))
    print(f"Model downloaded successfully to {MODEL_LOCAL_PATH}")


# ============================================================================
# INITIALIZATION - Runs once when container starts
# ============================================================================

print("=" * 60)
print("SliceMe Runpods Handler Initialization")
print("=" * 60)

# Check GPU availability
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
else:
    print("⚠️  WARNING: CUDA not available! Model will run on CPU (SLOW!)")

# Download model from S3
print("\nChecking for model...")
download_model_from_s3()

# Load model and move to GPU
print(f"\nLoading YOLO model from {MODEL_LOCAL_PATH}...")
model = YOLO(str(MODEL_LOCAL_PATH))

if torch.cuda.is_available():
    model.to('cuda')
    print("✓ Model loaded on GPU")
else:
    print("✓ Model loaded on CPU")

# Inference must use the resolution the model was trained at (stored in the checkpoint).
MODEL_IMGSZ = model.overrides.get("imgsz", 1280)
print(f"Classes: {model.names}")
print(f"Inference size: {MODEL_IMGSZ}")

print("=" * 60)
print("Initialization complete! Ready to process requests.")
print("=" * 60)


def to_rgb(image):
    """Return a 3-channel RGB image, placing transparent areas on white."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def handler(event):
    """
    Runpods serverless function handler.

    Expects:
    {
        "input": {
            "image": "base64_encoded_image",
            "confidence": 0.25         # optional, default 0.25
        }
    }

    The model is trained on whole emails, so inference is a single pass over
    the full image (no tiling). Boxes are [x1, y1, x2, y2] in pixels of the
    submitted image.
    """
    try:
        job_input = event["input"]
        image_b64 = job_input["image"]
        confidence = job_input.get("confidence", 0.25)

        print(f"Processing image (confidence={confidence}, imgsz={MODEL_IMGSZ})")

        # Decode image
        image_bytes = base64.b64decode(image_b64)
        image = to_rgb(Image.open(io.BytesIO(image_bytes)))

        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Single full-image pass with the model loaded at startup
        result = model.predict(
            image,
            imgsz=MODEL_IMGSZ,
            conf=confidence,
            device=device,
            verbose=False,
        )[0]

        # Parse detections
        detections = []
        for box in result.boxes:
            class_id = int(box.cls)
            detections.append({
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": float(box.conf),
                "bbox": [float(v) for v in box.xyxy[0].tolist()],
            })

        print(f"✓ Inference complete: found {len(detections)} detections")

        return {
            "success": True,
            "detections": detections,
            "count": len(detections),
            "device": device,
        }

    except Exception as e:
        print(f"✗ Error during inference: {str(e)}")
        import traceback
        traceback.print_exc()

        return {
            "success": False,
            "error": str(e),
            "count": 0,
            "detections": [],
        }


if __name__ == "__main__":
    print("\nStarting Runpods serverless handler...")
    runpod.serverless.start({"handler": handler})
