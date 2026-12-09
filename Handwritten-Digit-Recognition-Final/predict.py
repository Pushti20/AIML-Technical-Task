
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"

app = FastAPI(
    title="Handwritten Digit Recognition API",
    docs_url=None,
    redoc_url=None
)

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    response = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title="Handwritten Digit Recognition API"
    )

    html = response.body.decode("utf-8")

    html = html.replace(
        "</head>",
        """
        <style>
            /* Hide Swagger top navigation */
            .swagger-ui .topbar {
                display: none !important;
            }

            /* Hide OpenAPI JSON link */
            .swagger-ui .info a {
                display: none !important;
            }
        </style>
        </head>
        """
    )

    return HTMLResponse(content=html)


class DigitInput(BaseModel):
    pixels: list[list[float]]


def validate_pixels(value):
    pixels = np.asarray(value, dtype=float)

    if pixels.shape != (8, 8):
        raise ValueError("Input must be an 8x8 matrix.")

    if not np.isfinite(pixels).all() or np.any(
        (pixels < 0) | (pixels > 16)
    ):
        raise ValueError(
            "Pixel values must be finite numbers between 0 and 16."
        )

    return pixels.reshape(1, 64)


def predict_from_matrix(value):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Model not found. Run python train.py first."
        )

    pixels = validate_pixels(value)
    model = joblib.load(MODEL_PATH)

    digit = int(model.predict(pixels)[0])
    probabilities = model.predict_proba(pixels)[0]

    return {
        "predicted_digit": digit,
        "probabilities": {
            str(int(label)): float(prob)
            for label, prob in zip(
                model.classes_,
                probabilities
            )
        },
    }

@app.get("/")
def home():
    return {
        "message": "Digit Recognition API is running"
    }

@app.post("/predict")
def api_predict(data: DigitInput):
    try:
        return predict_from_matrix(data.pixels)

    except (ValueError, FileNotFoundError) as error:
        status_code = (
            400 if isinstance(error, ValueError) else 503
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(error)
        )

def main():
    parser = argparse.ArgumentParser(
        description="Predict a digit from an 8x8 JSON pixel matrix."
    )

    parser.add_argument(
        "input_json",
        nargs="?",
        default="example_input.json"
    )

    path = Path(parser.parse_args().input_json)

    if not path.is_absolute():
        path = Path.cwd() / path

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    pixels = (
        payload["pixels"]
        if isinstance(payload, dict)
        else payload
    )

    print(
        json.dumps(
            predict_from_matrix(pixels),
            indent=2
        )
    )


if __name__ == "__main__":
    try:
        main()

    except (
        ValueError,
        FileNotFoundError,
        KeyError,
        json.JSONDecodeError
    ) as error:
        raise SystemExit(f"Prediction error: {error}")
