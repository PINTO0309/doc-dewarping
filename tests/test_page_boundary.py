from __future__ import annotations

import unittest

import cv2
import numpy as np

from dewarping.cli import build_parser
from dewarping.dewarp import (
    _QualityMetrics,
    _candidate_is_acceptable,
    _filter_segments_by_geometry_support,
)
from dewarping.linesegs import LineSegments, PageBoundary, _extract_page_boundary
from dewarping.optimize import (
    BoundaryCostFunction,
    ProblemData,
    initial_params,
    pack_theta,
)
from dewarping.textline import extract_text_features


def _curved_page_mask() -> np.ndarray:
    mask = np.zeros((480, 360), dtype=np.uint8)
    xs = np.linspace(55, 305, 100)
    ys = np.linspace(60, 425, 120)
    top = np.column_stack([xs, 55 + 8 * np.sin(np.linspace(0, np.pi, len(xs)))])
    right = np.column_stack([305 + 4 * np.sin(np.linspace(0, np.pi, len(ys))), ys])
    bottom = np.column_stack(
        [xs[::-1], 425 - 6 * np.sin(np.linspace(0, np.pi, len(xs)))]
    )
    left = np.column_stack(
        [55 - 3 * np.sin(np.linspace(0, np.pi, len(ys))), ys[::-1]]
    )
    contour = np.vstack([top, right, bottom, left]).round().astype(np.int32)
    cv2.fillPoly(mask, [contour], 1)
    return mask


class PageBoundaryExtractionTests(unittest.TestCase):
    def test_extracts_and_labels_curved_page_sides(self) -> None:
        boundary = _extract_page_boundary(_curved_page_mask())
        self.assertIsNotNone(boundary)
        assert boundary is not None
        for _, side in boundary.sides:
            self.assertEqual(side.shape, (50, 2))
            self.assertTrue(np.all(np.isfinite(side)))
        self.assertLess(boundary.top[:, 1].mean(), boundary.bottom[:, 1].mean())
        self.assertLess(boundary.left[:, 0].mean(), boundary.right[:, 0].mean())
        # Three-percent corner trimming keeps samples away from the polygon extrema.
        self.assertGreater(boundary.top[:, 0].min(), 55.0)
        self.assertLess(boundary.top[:, 0].max(), 305.0)

    def test_rejects_page_touching_image_edge(self) -> None:
        mask = np.zeros((300, 240), dtype=np.uint8)
        cv2.rectangle(mask, (0, 30), (210, 270), 1, -1)
        self.assertIsNone(_extract_page_boundary(mask))

    def test_rejects_strongly_nonconvex_region(self) -> None:
        mask = np.zeros((360, 360), dtype=np.uint8)
        points = np.array(
            [
                (35, 35),
                (325, 35),
                (325, 325),
                (250, 325),
                (250, 100),
                (110, 100),
                (110, 325),
                (35, 325),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [points], 1)
        self.assertIsNone(_extract_page_boundary(mask))


class TextMaskTests(unittest.TestCase):
    def test_paper_mask_removes_background_text_like_components(self) -> None:
        gray = np.full((300, 400), 245, dtype=np.uint8)
        for y, x0 in ((35, 40), (150, 90)):
            for i in range(9):
                x = x0 + i * 18
                cv2.rectangle(gray, (x, y), (x + 8, y + 10), 20, -1)
        paper = np.zeros_like(gray)
        cv2.rectangle(paper, (50, 90), (350, 260), 1, -1)

        unmasked = extract_text_features(gray)
        masked = extract_text_features(gray, mask=paper)

        self.assertEqual(len(unmasked.lines), 2)
        self.assertEqual(len(masked.lines), 1)
        self.assertGreater(masked.lines[0].centers[:, 1].mean(), 100.0)

    def test_structural_filter_rejects_short_illustration_like_line(self) -> None:
        gray = np.full((340, 600), 245, dtype=np.uint8)
        for y in (60, 125):
            for i in range(14):
                x = 35 + i * 25
                cv2.rectangle(gray, (x, y), (x + 10, y + 12), 20, -1)
        for i in range(9):
            x = 150 + i * 18
            cv2.rectangle(gray, (x, 230), (x + 8, 240), 20, -1)

        text = extract_text_features(gray)

        self.assertEqual(len(text.lines), 3)
        self.assertEqual(len(text.high_confidence_lines), 2)
        self.assertTrue(text.uses_confidence_filter)

    def test_short_text_uses_legacy_fallback(self) -> None:
        gray = np.full((260, 420), 245, dtype=np.uint8)
        for y in (60, 145):
            for i in range(9):
                x = 45 + i * 20
                cv2.rectangle(gray, (x, y), (x + 8, y + 10), 20, -1)

        text = extract_text_features(gray)

        self.assertEqual(len(text.lines), 2)
        self.assertEqual(len(text.high_confidence_lines), 0)
        self.assertFalse(text.uses_confidence_filter)


class SegmentSupportTests(unittest.TestCase):
    def test_keeps_text_and_perimeter_segments_but_rejects_illustration(self) -> None:
        gray = np.full((340, 600), 245, dtype=np.uint8)
        for y in (60, 125):
            for i in range(14):
                x = 35 + i * 25
                cv2.rectangle(gray, (x, y), (x + 10, y + 12), 20, -1)
        text = extract_text_features(gray)
        x = np.linspace(25.0, 575.0, 20)
        y = np.linspace(25.0, 315.0, 20)
        boundary = PageBoundary(
            top=np.column_stack([x, np.full_like(x, 25.0)]),
            bottom=np.column_stack([x, np.full_like(x, 315.0)]),
            left=np.column_stack([np.full_like(y, 25.0), y]),
            right=np.column_stack([np.full_like(y, 575.0), y]),
        )
        segments = LineSegments(
            np.array(
                [
                    [40.0, 65.0, 60.0, 65.0],
                    [200.0, 28.0, 225.0, 28.0],
                    [280.0, 240.0, 300.0, 260.0],
                ]
            )
        )

        filtered = _filter_segments_by_geometry_support(segments, text, boundary)

        self.assertEqual(len(filtered), 2)
        np.testing.assert_array_equal(filtered.segments, segments.segments[:2])


class BoundaryCostTests(unittest.TestCase):
    @staticmethod
    def _boundary() -> PageBoundary:
        x = np.linspace(55.0, 345.0, 20)
        y = np.linspace(55.0, 445.0, 20)
        return PageBoundary(
            top=np.column_stack([x, 55.0 + 4.0 * np.sin(np.linspace(0, np.pi, 20))]),
            bottom=np.column_stack([x, 445.0 - 3.0 * np.sin(np.linspace(0, np.pi, 20))]),
            left=np.column_stack([55.0 + np.sin(np.linspace(0, np.pi, 20)), y]),
            right=np.column_stack([345.0 - np.sin(np.linspace(0, np.pi, 20)), y]),
        )

    def test_boundary_analytic_jacobian_matches_finite_difference(self) -> None:
        data = ProblemData(
            line_points=[
                np.column_stack([np.linspace(90.0, 300.0, 12), np.full(12, 150.0)]),
                np.column_stack([np.linspace(90.0, 300.0, 12), np.full(12, 180.0)]),
            ],
            block_of_line=[0, 0],
            alignments=["none"],
            segments=np.empty((0, 4)),
            img_w=400,
            img_h=500,
            mean_text_size=12.0,
            use_line_term=False,
        )
        params = initial_params(400, 500)
        params.a[:] = [0.02, 0.08, -0.03, 0.01]
        params.rvec[:] = [0.03, -0.04, 0.02]
        params.f = 620.0
        theta = pack_theta(params)
        cost = BoundaryCostFunction(data, params, self._boundary(), 0.5)

        cost.reset_cache()
        analytic = cost.jacobian(theta)
        numeric = np.empty_like(analytic)
        eps = 1e-6
        for j in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[j] = eps
            cost.reset_cache()
            plus = cost.residuals(theta + delta)
            cost.reset_cache()
            minus = cost.residuals(theta - delta)
            numeric[:, j] = (plus - minus) / (2.0 * eps)
        relative_error = np.linalg.norm(analytic - numeric) / max(
            1.0, np.linalg.norm(numeric)
        )
        self.assertLess(relative_error, 2e-4)


class CandidateGateTests(unittest.TestCase):
    def test_accepts_boundary_gain_with_preserved_text(self) -> None:
        baseline = _QualityMetrics(10.0, 5.0, (0.02, 0.02, 0.02, 0.02))
        candidate = _QualityMetrics(10.4, 5.1, (0.008, 0.008, 0.008, 0.008))
        self.assertTrue(_candidate_is_acceptable(baseline, candidate, 12.0))

    def test_rejects_text_regression_or_insufficient_boundary_gain(self) -> None:
        baseline = _QualityMetrics(10.0, 5.0, (0.02, 0.02, 0.02, 0.02))
        bad_text = _QualityMetrics(11.0, 5.1, (0.006, 0.006, 0.006, 0.006))
        weak_boundary = _QualityMetrics(10.1, 5.1, (0.015, 0.015, 0.015, 0.015))
        self.assertFalse(_candidate_is_acceptable(baseline, bad_text, 12.0))
        self.assertFalse(_candidate_is_acceptable(baseline, weak_boundary, 12.0))


class CliTests(unittest.TestCase):
    def test_page_boundary_is_enabled_by_default_and_can_be_disabled(self) -> None:
        parser = build_parser()
        self.assertFalse(parser.parse_args(["in.png", "out.png"]).no_page_boundary)
        self.assertTrue(
            parser.parse_args(
                ["in.png", "out.png", "--no-page-boundary"]
            ).no_page_boundary
        )


if __name__ == "__main__":
    unittest.main()
