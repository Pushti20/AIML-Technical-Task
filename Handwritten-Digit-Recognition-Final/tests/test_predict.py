import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from predict import app, predict_from_matrix, validate_pixels

ROOT = Path(__file__).resolve().parents[1]


class PredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.pixels = json.loads((ROOT / "example_input.json").read_text(encoding="utf-8"))["pixels"]

    def test_home_endpoint(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("message", response.json())

    def test_valid_matrix_prediction(self):
        result = predict_from_matrix(self.pixels)
        self.assertIn(result["predicted_digit"], range(10))
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)

    def test_valid_prediction_endpoint(self):
        response = self.client.post("/predict", json={"pixels": self.pixels})
        self.assertEqual(response.status_code, 200)
        self.assertIn("predicted_digit", response.json())
        self.assertIn("probabilities", response.json())

    def test_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            validate_pixels([[0] * 7 for _ in range(8)])

    def test_out_of_range_pixels(self):
        pixels = [[0] * 8 for _ in range(8)]
        pixels[0][0] = 17
        with self.assertRaises(ValueError):
            validate_pixels(pixels)

    def test_non_finite_pixels(self):
        pixels = [[0] * 8 for _ in range(8)]
        pixels[0][0] = float("nan")
        with self.assertRaises(ValueError):
            validate_pixels(pixels)


if __name__ == "__main__":
    unittest.main()
