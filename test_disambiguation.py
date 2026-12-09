"""Unit test cho src/char_disambiguation.py (phân biệt 6/8/9 bằng lỗ khép kín)."""
import unittest
import numpy as np
import cv2

from src.char_disambiguation import analyze_holes, disambiguate_689, disambiguate_ah


def render_digit(ch: str, scale: float = 0.9, thickness: int = 2) -> np.ndarray:
    img = np.zeros((28, 28), np.uint8)
    (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    cv2.putText(img, ch, ((28 - tw) // 2, (28 + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
    return img


class TestDisambiguation(unittest.TestCase):
    def test_hole_counts(self):
        self.assertEqual(analyze_holes(render_digit("8"))["n_holes"], 2)
        self.assertEqual(analyze_holes(render_digit("6"))["n_holes"], 1)
        self.assertEqual(analyze_holes(render_digit("9"))["n_holes"], 1)
        self.assertEqual(analyze_holes(render_digit("1"))["n_holes"], 0)

    def test_hole_position(self):
        self.assertGreater(analyze_holes(render_digit("6"))["rels"][0], 0.55)   # lỗ nửa dưới
        self.assertLess(analyze_holes(render_digit("9"))["rels"][0], 0.45)      # lỗ nửa trên

    def test_fix_when_network_is_unsure(self):
        self.assertEqual(disambiguate_689(render_digit("6"), [("9", .79), ("6", .20)], .79), "6")
        self.assertEqual(disambiguate_689(render_digit("9"), [("6", .75), ("9", .22)], .75), "9")
        self.assertEqual(disambiguate_689(render_digit("8"), [("6", .70), ("8", .25)], .70), "8")

    def test_no_override_when_network_is_confident(self):
        self.assertIsNone(disambiguate_689(render_digit("6"), [("9", .95), ("6", .04)], .95))

    def test_no_override_outside_689(self):
        self.assertIsNone(disambiguate_689(render_digit("6"), [("9", .79), ("5", .15)], .79))

    def test_robust_to_speckle_noise(self):
        rng = np.random.RandomState(0)
        for ch, wrong in (("6", "9"), ("9", "6")):
            noisy = np.clip(render_digit(ch).astype(float) + rng.randn(28, 28) * 25, 0, 255).astype(np.uint8)
            self.assertEqual(disambiguate_689(noisy, [(wrong, .79), (ch, .20)], .79), ch)

    def test_disambiguate_ah(self):
        # Chữ H bị đoán nhầm thành A khi confidence thấp -> phải được sửa về H
        img_h = render_digit("H")
        self.assertEqual(disambiguate_ah(img_h, [("A", 0.45), ("H", 0.20)], 0.45), "H")

        # Chữ A được đoán là A -> giữ nguyên A
        img_a = render_digit("A")
        self.assertEqual(disambiguate_ah(img_a, [("A", 0.70), ("H", 0.15)], 0.70), "A")

        # Chữ A bị đoán nhầm là H -> phải được sửa về A
        self.assertEqual(disambiguate_ah(img_a, [("H", 0.50), ("A", 0.30)], 0.50), "A")

        # Không can thiệp nếu mạng đã đoán chắc chắn (> 0.88)
        self.assertIsNone(disambiguate_ah(img_h, [("A", 0.95), ("H", 0.02)], 0.95))


if __name__ == "__main__":
    unittest.main()
