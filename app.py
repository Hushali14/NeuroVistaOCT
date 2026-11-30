import base64
from io import BytesIO
import numpy as np
from PIL import Image
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

CKPT_PATH = r"E:\Neurovista_OCT\outputs\effb0_unet_clean\best_effb0_unet.keras"
IMG_SIZE = 512

CLASS_META = [
    {
        "class_id": 0,
        "label": "Background / Vitreous Space",
        "meaning": "Uncolored space above the retinal surface",
        "color_name": "Uncolored (Original Scan)",
        "rgb": [0, 0, 0],
        "hex": "#000000",
    },
    {
        "class_id": 1,
        "label": "Upper Retinal Band (Layer 1)",
        "meaning": "Upper macular layer band traced by the model",
        "color_name": "Coral Red",
        "rgb": [255, 89, 94],
        "hex": "#FF595E",
    },
    {
        "class_id": 2,
        "label": "Mid-Upper Retinal Band (Layer 2)",
        "meaning": "Middle-upper retinal contour band",
        "color_name": "Amber",
        "rgb": [255, 202, 58],
        "hex": "#FFCA3A",
    },
    {
        "class_id": 3,
        "label": "Thin Inner Boundary (Layer 3)",
        "meaning": "Thin band between mid and lower layers (sensitive in 5-epoch run)",
        "color_name": "Lime Green",
        "rgb": [138, 201, 38],
        "hex": "#8AC926",
    },
    {
        "class_id": 4,
        "label": "Thin Outer Boundary (Layer 4)",
        "meaning": "Thin outer/choroidal boundary band (sensitive in 5-epoch run)",
        "color_name": "Ocean Blue",
        "rgb": [25, 130, 196],
        "hex": "#1982C4",
    },
    {
        "class_id": 5,
        "label": "Deep / Sub-Retinal Region (Layer 5)",
        "meaning": "Deeper lower region below the segmented retinal bands",
        "color_name": "Violet",
        "rgb": [106, 76, 147],
        "hex": "#6A4C93",
    },
]

CLASS_COLORS = np.array([item["rgb"] for item in CLASS_META], dtype=np.uint8)

app = FastAPI(title="NeuroVista OCT Segmentation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model(CKPT_PATH, compile=False)


def preprocess_oct_bytes(raw_bytes: bytes) -> tuple[np.ndarray, Image.Image]:
    gray_img = (
        Image.open(BytesIO(raw_bytes))
        .convert("L")
        .resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
    )
    arr = np.asarray(gray_img, dtype=np.float32)
    arr3 = np.repeat(arr[..., None], 3, axis=-1)
    arr3 = tf.keras.applications.efficientnet.preprocess_input(arr3)
    return np.expand_dims(arr3, axis=0), gray_img.convert("RGB")


def render_overlay_png_bytes(base_rgb: Image.Image, mask: np.ndarray, alpha: float = 0.45) -> bytes:
    base_arr = np.asarray(base_rgb, dtype=np.float32)
    color_mask = CLASS_COLORS[mask].astype(np.float32)

    fg = mask > 0
    blended = base_arr.copy()
    blended[fg] = (1.0 - alpha) * base_arr[fg] + alpha * color_mask[fg]

    out_img = Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
    buf = BytesIO()
    out_img.save(buf, format="PNG")
    return buf.getvalue()


def build_legend_summary(mask: np.ndarray) -> tuple[dict[str, float], list[dict]]:
    total = mask.size
    class_pixel_ratios: dict[str, float] = {}
    legend_summary: list[dict] = []

    for meta in CLASS_META:
        cid = meta["class_id"]
        ratio = round(float(np.sum(mask == cid) / total), 4)
        pct = round(ratio * 100.0, 2)
        class_pixel_ratios[str(cid)] = ratio
        legend_summary.append(
            {
                "class_id": cid,
                "label": meta["label"],
                "meaning": meta["meaning"],
                "color_name": meta["color_name"],
                "hex": meta["hex"],
                "rgb": meta["rgb"],
                "pixel_ratio": ratio,
                "percentage": pct,
            }
        )

    return class_pixel_ratios, legend_summary


async def run_segmentation(file: UploadFile):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        x, base_rgb = preprocess_oct_bytes(raw)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    probs = model.predict(x, verbose=0)[0]
    mask = np.argmax(probs, axis=-1).astype(np.uint8)
    class_pixel_ratios, legend_summary = build_legend_summary(mask)
    png_bytes = render_overlay_png_bytes(base_rgb, mask)
    return mask, class_pixel_ratios, legend_summary, png_bytes


@app.get("/health")
def health():
    return {"status": "ok", "model": "EffB0_UNet_OCT", "input_size": IMG_SIZE}


@app.post("/predict-oct")
async def predict_oct(file: UploadFile = File(...)):
    mask, class_pixel_ratios, legend_summary, png_bytes = await run_segmentation(file)
    return {
        "filename": file.filename,
        "mask_shape": list(mask.shape),
        "class_pixel_ratios": class_pixel_ratios,
        "legend_summary": legend_summary,
        "overlay_png_base64": base64.b64encode(png_bytes).decode("utf-8"),
    }


@app.post("/predict-oct-overlay")
async def predict_oct_overlay(file: UploadFile = File(...)):
    _, _, _, png_bytes = await run_segmentation(file)
    return Response(content=png_bytes, media_type="image/png")