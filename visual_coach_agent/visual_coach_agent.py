"""
Visual Coach Agent for Jieziyuan Huazhuan Multi-Agent System
=============================================================
This agent evaluates student Chinese painting submissions by comparing them to
reference panels and provides detailed critique with visual heatmaps.

Evaluation Metrics:
- Stroke centerline accuracy (中锋判定)
- Ink gradation and tones (墨分五色)
- Composition and white space (留白与重心)

Author: Jieziyuan Huazhuan Project
License: Educational Use
"""

import json
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder for numpy types"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)


class EvaluationCriterion(Enum):
    """Traditional Chinese painting evaluation criteria (六法论)"""
    BONE_METHOD = "骨法用笔"  # Structural use of brush
    INK_TONES = "墨分五色"  # Five tones of ink
    VOID_SOLID = "虚实相生"  # Balance of void and solid
    QI_YUN = "气韵生动"  # Spirit resonance
    FORM_LIKENESS = "应物象形"  # Correspondence to form
    COLOR_LAYING = "随类赋彩"  # Appropriate coloring


@dataclass
class StrokeMetrics:
    """Metrics for evaluating brush strokes"""
    centerline_deviation: float  # 0.0-1.0, lower is better
    stroke_consistency: float  # 0.0-1.0, higher is better
    pressure_variation: float  # 0.0-1.0, appropriate range
    angle_accuracy: float  # 0.0-1.0, higher is better
    
    def overall_score(self) -> float:
        """Calculate weighted overall stroke score"""
        return (
            (1 - self.centerline_deviation) * 0.4 +
            self.stroke_consistency * 0.3 +
            self.pressure_variation * 0.15 +
            self.angle_accuracy * 0.15
        )


@dataclass
class InkMetrics:
    """Metrics for evaluating ink usage and gradation"""
    tone_distribution: Dict[str, float]  # Distribution of 5 ink tones
    wetness_timing: float  # 0.0-1.0, timing of wet technique
    contrast_balance: float  # 0.0-1.0, local contrast quality
    broken_ink_quality: float  # 0.0-1.0, 破墨法效果
    
    def overall_score(self) -> float:
        """Calculate weighted overall ink score"""
        tone_variety = len([v for v in self.tone_distribution.values() if v > 0.05])
        tone_score = min(tone_variety / 3, 1.0)  # Expect 3+ tones
        
        return (
            tone_score * 0.3 +
            self.wetness_timing * 0.25 +
            self.contrast_balance * 0.25 +
            self.broken_ink_quality * 0.2
        )


@dataclass
class CompositionMetrics:
    """Metrics for evaluating composition and spatial arrangement"""
    void_ratio: float  # Proportion of white space (留白)
    balance_offset: Tuple[float, float]  # Center of gravity offset
    element_facing: float  # 0.0-1.0, elements facing each other
    rhythm_flow: float  # 0.0-1.0, visual flow quality
    
    def overall_score(self) -> float:
        """Calculate weighted overall composition score"""
        # Optimal void ratio is 0.3-0.5 (30-50% white space)
        void_score = 1.0 - abs(self.void_ratio - 0.4) * 2
        void_score = max(0, void_score)
        
        # Balance should be slightly offset (not centered)
        balance_score = 1.0 - min(
            np.linalg.norm(self.balance_offset) / 0.3, 
            1.0
        )
        
        return (
            void_score * 0.35 +
            balance_score * 0.25 +
            self.element_facing * 0.2 +
            self.rhythm_flow * 0.2
        )


@dataclass
class CritiqueAdvice:
    """Structured advice for improvement"""
    criterion: str  # Which criterion needs work
    issue_zh: str  # Chinese description of issue
    issue_en: str  # English description
    correction_zh: str  # Chinese correction advice
    correction_en: str  # English correction
    severity: str  # "minor", "moderate", "major"
    example_drill_id: Optional[str] = None


class VisualCoachAgent:
    """
    Analyzes student Chinese painting submissions and provides detailed critique
    based on traditional evaluation criteria and visual analysis.
    """
    
    def __init__(self, reference_db_path: Optional[str] = None):
        self.reference_db_path = reference_db_path
        self.critique_templates = self._load_critique_templates()
        
    def _load_critique_templates(self) -> Dict[str, Dict[str, str]]:
        """Load bilingual critique templates for common issues"""
        return {
            "centerline_deviation": {
                "zh": "收笔回锋略短，笔画偏离中锋",
                "en": "Return-tip slightly short, stroke deviates from center",
                "correction_zh": "练习中锋直线，保持笔尖居中行走",
                "correction_en": "Practice centered straight strokes, keep tip centered"
            },
            "inconsistent_pressure": {
                "zh": "提按过度，线条忽粗忽细",
                "en": "Excessive pressure variation, lines irregularly thick and thin",
                "correction_zh": "稳定运笔速度，轻重变化要自然",
                "correction_en": "Stabilize brush speed, pressure changes should be natural"
            },
            "poor_ink_gradation": {
                "zh": "墨色层次不明显，缺少浓淡变化",
                "en": "Ink tones lack clarity, missing light-dark variation",
                "correction_zh": "先练习调墨，掌握浓、淡、干、湿四种墨色",
                "correction_en": "Practice ink mixing first, master concentrated, light, dry, wet tones"
            },
            "timing_wetness": {
                "zh": "趁湿皴擦时机不对，墨色未能自然晕染",
                "en": "Wrong timing for wet-on-wet technique, ink did not blend naturally",
                "correction_zh": "在第一层墨半干时加第二层，观察晕染效果",
                "correction_en": "Add second layer when first is half-dry, observe blending effect"
            },
            "insufficient_void": {
                "zh": "画面过满，留白不足，缺少气韵",
                "en": "Composition too dense, insufficient white space, lacks breath",
                "correction_zh": "记住'计白当黑'原则，空白也是画面的一部分",
                "correction_en": "Remember 'regard white as black' principle, void is part of composition"
            },
            "centered_composition": {
                "zh": "主体过于居中，缺少重心偏移",
                "en": "Subject too centered, lacks gravity offset",
                "correction_zh": "主体偏左或偏右三分之一处，形成视觉张力",
                "correction_en": "Place subject at one-third mark left or right, create visual tension"
            },
            "elements_not_facing": {
                "zh": "叶叶不相顾，排列过于平齐",
                "en": "Elements not facing each other, arranged too uniformly",
                "correction_zh": "让枝叶有呼应关系，避免平行排列",
                "correction_en": "Create dialogue between branches and leaves, avoid parallel arrangement"
            },
            "broken_ink_poor": {
                "zh": "破墨法使用不当，先浓后淡顺序错误",
                "en": "Broken-ink technique misused, wrong sequence of dark-then-light",
                "correction_zh": "应先画淡墨，趁湿加浓墨，让墨色自然融合",
                "correction_en": "Paint light ink first, add dark while wet, let tones blend naturally"
            }
        }
    
    def analyze_stroke_quality(
        self, 
        student_image: np.ndarray,
        reference_image: Optional[np.ndarray] = None
    ) -> StrokeMetrics:
        """
        Analyze brush stroke quality using computer vision.
        
        Args:
            student_image: Student's painting as numpy array
            reference_image: Optional reference image for comparison
            
        Returns:
            StrokeMetrics with detailed analysis
        """
        # Convert to grayscale for analysis
        if len(student_image.shape) == 3:
            gray = cv2.cvtColor(student_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = student_image
        
        # 1. Centerline deviation (medial axis transform)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        
        # Skeletonize to find centerline
        skeleton = self._skeletonize(binary)
        
        # Calculate deviation from centerline
        deviation = self._calculate_centerline_deviation(binary, skeleton)
        
        # 2. Stroke consistency (width variation)
        consistency = self._calculate_stroke_consistency(binary)
        
        # 3. Pressure variation (grayscale intensity variation)
        pressure_var = self._calculate_pressure_variation(gray, binary)
        
        # 4. Angle accuracy (if reference provided)
        if reference_image is not None:
            angle_accuracy = self._compare_stroke_angles(
                student_image, 
                reference_image
            )
        else:
            angle_accuracy = 0.75  # Default neutral score
        
        return StrokeMetrics(
            centerline_deviation=deviation,
            stroke_consistency=consistency,
            pressure_variation=pressure_var,
            angle_accuracy=angle_accuracy
        )
    
    def analyze_ink_quality(
        self, 
        student_image: np.ndarray
    ) -> InkMetrics:
        """
        Analyze ink tone distribution and gradation quality.
        
        Args:
            student_image: Student's painting as numpy array
            
        Returns:
            InkMetrics with ink quality analysis
        """
        if len(student_image.shape) == 3:
            gray = cv2.cvtColor(student_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = student_image
        
        # 1. Analyze tone distribution (墨分五色)
        tone_dist = self._analyze_tone_distribution(gray)
        
        # 2. Wetness timing (edge blur analysis)
        wetness = self._analyze_wetness_quality(gray)
        
        # 3. Local contrast balance
        contrast = self._analyze_contrast_balance(gray)
        
        # 4. Broken ink quality (gradient smoothness)
        broken_ink = self._analyze_broken_ink_quality(gray)
        
        return InkMetrics(
            tone_distribution=tone_dist,
            wetness_timing=wetness,
            contrast_balance=contrast,
            broken_ink_quality=broken_ink
        )
    
    def analyze_composition(
        self, 
        student_image: np.ndarray
    ) -> CompositionMetrics:
        """
        Analyze spatial composition and white space usage.
        
        Args:
            student_image: Student's painting as numpy array
            
        Returns:
            CompositionMetrics with layout analysis
        """
        if len(student_image.shape) == 3:
            gray = cv2.cvtColor(student_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = student_image
        
        # 1. Calculate void (white space) ratio
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
        void_ratio = np.sum(binary == 255) / binary.size
        
        # 2. Find center of gravity (重心)
        _, ink_binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        moments = cv2.moments(ink_binary)
        if moments['m00'] != 0:
            cx = moments['m10'] / moments['m00']
            cy = moments['m01'] / moments['m00']
            h, w = gray.shape
            # Normalize to -1.0 to 1.0 range
            balance_offset = ((cx - w/2) / (w/2), (cy - h/2) / (h/2))
        else:
            balance_offset = (0.0, 0.0)
        
        # 3. Element facing analysis (requires contour detection)
        element_facing = self._analyze_element_facing(ink_binary)
        
        # 4. Rhythm and flow (gradient direction consistency)
        rhythm = self._analyze_rhythm_flow(gray)
        
        return CompositionMetrics(
            void_ratio=void_ratio,
            balance_offset=balance_offset,
            element_facing=element_facing,
            rhythm_flow=rhythm
        )
    
    def generate_critique(
        self,
        student_image_path: str,
        reference_image_path: Optional[str] = None,
        lesson_rubric: Optional[Dict] = None
    ) -> Dict:
        """
        Complete critique generation pipeline.
        
        Args:
            student_image_path: Path to student's submission
            reference_image_path: Optional path to reference image
            lesson_rubric: Lesson-specific rubric with criteria
            
        Returns:
            Comprehensive critique dictionary with scores and advice
        """
        # Load images
        student_img = cv2.imread(student_image_path)
        reference_img = None
        if reference_image_path:
            reference_img = cv2.imread(reference_image_path)
        
        if student_img is None:
            return {"error": "Could not load student image"}
        
        # Run all analyses
        stroke_metrics = self.analyze_stroke_quality(student_img, reference_img)
        ink_metrics = self.analyze_ink_quality(student_img)
        composition_metrics = self.analyze_composition(student_img)
        
        # Calculate overall scores
        scores = {
            "strokes": round(stroke_metrics.overall_score(), 2),
            "ink": round(ink_metrics.overall_score(), 2),
            "composition": round(composition_metrics.overall_score(), 2)
        }
        
        # Weighted overall score (matching schema: 0.4笔、0.3墨、0.3构图)
        overall_score = (
            scores["strokes"] * 0.4 +
            scores["ink"] * 0.3 +
            scores["composition"] * 0.3
        )
        scores["overall"] = round(overall_score, 2)
        
        # Generate heatmaps
        heatmap_paths = self._generate_heatmaps(
            student_img, 
            stroke_metrics, 
            ink_metrics, 
            composition_metrics
        )
        
        # Generate advice
        advice = self._generate_advice(
            stroke_metrics, 
            ink_metrics, 
            composition_metrics,
            lesson_rubric
        )
        
        # Determine next drill
        next_drill = self._suggest_next_drill(
            stroke_metrics, 
            ink_metrics, 
            composition_metrics
        )
        
        return {
            "score": scores,
            "heatmaps": heatmap_paths,
            "advice": [asdict(a) for a in advice],
            "next_drill_id": next_drill,
            "metrics_detail": {
                "stroke_metrics": asdict(stroke_metrics),
                "ink_metrics": asdict(ink_metrics),
                "composition_metrics": asdict(composition_metrics)
            }
        }
    
    def _generate_advice(
        self,
        stroke_metrics: StrokeMetrics,
        ink_metrics: InkMetrics,
        composition_metrics: CompositionMetrics,
        lesson_rubric: Optional[Dict] = None
    ) -> List[CritiqueAdvice]:
        """Generate prioritized advice based on metrics"""
        advice_list = []
        
        # Check stroke issues
        if stroke_metrics.centerline_deviation > 0.3:
            template = self.critique_templates["centerline_deviation"]
            advice_list.append(CritiqueAdvice(
                criterion=EvaluationCriterion.BONE_METHOD.value,
                issue_zh=template["zh"],
                issue_en=template["en"],
                correction_zh=template["correction_zh"],
                correction_en=template["correction_en"],
                severity="major" if stroke_metrics.centerline_deviation > 0.5 else "moderate",
                example_drill_id="s1-centerline-practice"
            ))
        
        if stroke_metrics.stroke_consistency < 0.6:
            template = self.critique_templates["inconsistent_pressure"]
            advice_list.append(CritiqueAdvice(
                criterion=EvaluationCriterion.BONE_METHOD.value,
                issue_zh=template["zh"],
                issue_en=template["en"],
                correction_zh=template["correction_zh"],
                correction_en=template["correction_en"],
                severity="moderate",
                example_drill_id="s1-pressure-control"
            ))
        
        # Check ink issues
        tone_variety = len([v for v in ink_metrics.tone_distribution.values() if v > 0.05])
        if tone_variety < 3:
            template = self.critique_templates["poor_ink_gradation"]
            advice_list.append(CritiqueAdvice(
                criterion=EvaluationCriterion.INK_TONES.value,
                issue_zh=template["zh"],
                issue_en=template["en"],
                correction_zh=template["correction_zh"],
                correction_en=template["correction_en"],
                severity="major",
                example_drill_id="s2-ink-mixing"
            ))
        
        if ink_metrics.broken_ink_quality < 0.5:
            template = self.critique_templates["broken_ink_poor"]
            advice_list.append(CritiqueAdvice(
                criterion=EvaluationCriterion.INK_TONES.value,
                issue_zh=template["zh"],
                issue_en=template["en"],
                correction_zh=template["correction_zh"],
                correction_en=template["correction_en"],
                severity="moderate",
                example_drill_id="s2-broken-ink-repeat"
            ))
        
        # Check composition issues
        if composition_metrics.void_ratio < 0.2:
            template = self.critique_templates["insufficient_void"]
            advice_list.append(CritiqueAdvice(
                criterion=EvaluationCriterion.VOID_SOLID.value,
                issue_zh=template["zh"],
                issue_en=template["en"],
                correction_zh=template["correction_zh"],
                correction_en=template["correction_en"],
                severity="major",
                example_drill_id="s3-composition-study"
            ))
        
        # Sort by severity
        severity_order = {"major": 0, "moderate": 1, "minor": 2}
        advice_list.sort(key=lambda x: severity_order[x.severity])
        
        return advice_list[:3]  # Return top 3 most important issues
    
    def _suggest_next_drill(
        self,
        stroke_metrics: StrokeMetrics,
        ink_metrics: InkMetrics,
        composition_metrics: CompositionMetrics
    ) -> str:
        """Suggest next practice drill based on weakest area"""
        stroke_score = stroke_metrics.overall_score()
        ink_score = ink_metrics.overall_score()
        composition_score = composition_metrics.overall_score()
        
        if stroke_score < ink_score and stroke_score < composition_score:
            if stroke_metrics.centerline_deviation > 0.4:
                return "s1-centerline-practice"
            else:
                return "s1-pressure-control"
        elif ink_score < composition_score:
            if ink_metrics.broken_ink_quality < 0.5:
                return "s2-broken-ink-repeat"
            else:
                return "s2-ink-gradation"
        else:
            if composition_metrics.void_ratio < 0.2:
                return "s3-void-space-study"
            else:
                return "s3-balance-practice"
    
    def _generate_heatmaps(
        self,
        student_img: np.ndarray,
        stroke_metrics: StrokeMetrics,
        ink_metrics: InkMetrics,
        composition_metrics: CompositionMetrics
    ) -> List[str]:
        """Generate visual heatmaps for different metrics"""
        output_paths = []
        
        # 1. Stroke centerline heatmap
        stroke_heatmap_path = "./heatmap_strokes.png"
        self._create_stroke_heatmap(student_img, stroke_metrics, stroke_heatmap_path)
        output_paths.append(stroke_heatmap_path)
        
        # 2. Ink tone distribution heatmap
        ink_heatmap_path = "./heatmap_ink.png"
        self._create_ink_heatmap(student_img, ink_metrics, ink_heatmap_path)
        output_paths.append(ink_heatmap_path)
        
        # 3. Composition balance heatmap
        comp_heatmap_path = "./heatmap_composition.png"
        self._create_composition_heatmap(student_img, composition_metrics, comp_heatmap_path)
        output_paths.append(comp_heatmap_path)
        
        return output_paths
    
    # Helper methods for detailed analysis
    
    def _skeletonize(self, binary_img: np.ndarray) -> np.ndarray:
        """Apply morphological skeletonization"""
        skeleton = np.zeros(binary_img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        temp = binary_img.copy()
        
        while True:
            eroded = cv2.erode(temp, element)
            opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, element)
            subset = temp - opened
            skeleton = cv2.bitwise_or(skeleton, subset)
            temp = eroded.copy()
            
            if cv2.countNonZero(temp) == 0:
                break
        
        return skeleton
    
    def _calculate_centerline_deviation(
        self, 
        binary: np.ndarray, 
        skeleton: np.ndarray
    ) -> float:
        """Calculate how much strokes deviate from centerline"""
        # Distance transform
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        
        # Sample skeleton points
        skeleton_points = np.column_stack(np.where(skeleton > 0))
        
        if len(skeleton_points) == 0:
            return 1.0  # Maximum deviation if no skeleton found
        
        # Calculate average width at skeleton points
        widths = []
        for y, x in skeleton_points:
            width = dist_transform[y, x] * 2  # Diameter
            widths.append(width)
        
        if not widths:
            return 1.0
        
        # Coefficient of variation as deviation metric
        mean_width = np.mean(widths)
        std_width = np.std(widths)
        
        if mean_width == 0:
            return 1.0
        
        cv = std_width / mean_width
        
        # Normalize to 0-1 range (cv > 0.5 is considered high deviation)
        deviation = min(cv / 0.5, 1.0)
        
        return deviation
    
    def _calculate_stroke_consistency(self, binary: np.ndarray) -> float:
        """Calculate stroke width consistency"""
        contours, _ = cv2.findContours(
            binary, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return 0.0
        
        # Calculate perimeter-to-area ratios
        ratios = []
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if perimeter > 0:
                ratio = area / (perimeter ** 2)
                ratios.append(ratio)
        
        if not ratios:
            return 0.0
        
        # Consistency is inverse of coefficient of variation
        mean_ratio = np.mean(ratios)
        std_ratio = np.std(ratios)
        
        if mean_ratio == 0:
            return 0.0
        
        consistency = 1.0 - min(std_ratio / mean_ratio, 1.0)
        
        return consistency
    
    def _calculate_pressure_variation(
        self, 
        gray: np.ndarray, 
        binary: np.ndarray
    ) -> float:
        """Calculate appropriate pressure variation in strokes"""
        # Invert so strokes are bright
        inverted = cv2.bitwise_not(gray)
        
        # Mask to only stroke areas
        masked = cv2.bitwise_and(inverted, inverted, mask=binary)
        
        # Calculate histogram of intensity in stroke areas
        stroke_pixels = masked[binary > 0]
        
        if len(stroke_pixels) == 0:
            return 0.0
        
        # Good pressure variation means 2-3 distinct intensity peaks
        hist, _ = np.histogram(stroke_pixels, bins=50, range=(0, 255))
        
        # Find peaks
        from scipy.signal import find_peaks
        peaks, _ = find_peaks(hist, height=len(stroke_pixels) * 0.02)
        
        # Optimal is 2-3 peaks (light, medium, dark)
        num_peaks = len(peaks)
        if num_peaks == 2 or num_peaks == 3:
            return 1.0
        elif num_peaks == 1 or num_peaks == 4:
            return 0.7
        else:
            return 0.4
    
    def _compare_stroke_angles(
        self, 
        student: np.ndarray, 
        reference: np.ndarray
    ) -> float:
        """Compare stroke angles between student and reference"""
        # Simplified: use gradient directions
        student_gray = cv2.cvtColor(student, cv2.COLOR_BGR2GRAY)
        ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        
        # Compute gradients
        student_gx = cv2.Sobel(student_gray, cv2.CV_64F, 1, 0, ksize=3)
        student_gy = cv2.Sobel(student_gray, cv2.CV_64F, 0, 1, ksize=3)
        student_angles = np.arctan2(student_gy, student_gx)
        
        ref_gx = cv2.Sobel(ref_gray, cv2.CV_64F, 1, 0, ksize=3)
        ref_gy = cv2.Sobel(ref_gray, cv2.CV_64F, 0, 1, ksize=3)
        ref_angles = np.arctan2(ref_gy, ref_gx)
        
        # Compare angle distributions
        angle_diff = np.abs(student_angles - ref_angles)
        angle_diff = np.minimum(angle_diff, 2 * np.pi - angle_diff)  # Wrap around
        
        # Average angular error
        mean_error = np.mean(angle_diff)
        
        # Normalize to 0-1 score (error < 30 degrees is good)
        accuracy = 1.0 - min(mean_error / (np.pi / 6), 1.0)
        
        return accuracy
    
    def _analyze_tone_distribution(self, gray: np.ndarray) -> Dict[str, float]:
        """Analyze distribution of five ink tones"""
        # Define ranges for five tones (0=white, 255=black in inverted)
        inverted = 255 - gray
        
        # Jiao (scorched): 200-255
        # Nong (dark): 150-199
        # Zhong (medium): 100-149
        # Dan (light): 50-99
        # Qing (pale): 10-49
        
        total_pixels = gray.size
        
        jiao = np.sum((inverted >= 200) & (inverted <= 255)) / total_pixels
        nong = np.sum((inverted >= 150) & (inverted < 200)) / total_pixels
        zhong = np.sum((inverted >= 100) & (inverted < 150)) / total_pixels
        dan = np.sum((inverted >= 50) & (inverted < 100)) / total_pixels
        qing = np.sum((inverted >= 10) & (inverted < 50)) / total_pixels
        
        return {
            "焦": round(jiao, 3),
            "浓": round(nong, 3),
            "重": round(zhong, 3),
            "淡": round(dan, 3),
            "清": round(qing, 3)
        }
    
    def _analyze_wetness_quality(self, gray: np.ndarray) -> float:
        """Analyze quality of wet-on-wet technique"""
        # Blur as proxy for wetness bleeding
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 50, 150)
        blurred_edges = cv2.Canny(blurred, 50, 150)
        
        # Good wetness shows softer edges
        edge_ratio = np.sum(blurred_edges) / (np.sum(edges) + 1)
        
        # Optimal ratio around 0.7-0.9
        if 0.7 <= edge_ratio <= 0.9:
            return 1.0
        else:
            return max(0, 1.0 - abs(edge_ratio - 0.8) / 0.3)
    
    def _analyze_contrast_balance(self, gray: np.ndarray) -> float:
        """Analyze local contrast balance"""
        # Split into regions
        h, w = gray.shape
        regions = [
            gray[0:h//2, 0:w//2],
            gray[0:h//2, w//2:w],
            gray[h//2:h, 0:w//2],
            gray[h//2:h, w//2:w]
        ]
        
        contrasts = []
        for region in regions:
            contrast = region.std()
            contrasts.append(contrast)
        
        # Good balance means similar contrast across regions
        mean_contrast = np.mean(contrasts)
        std_contrast = np.std(contrasts)
        
        if mean_contrast == 0:
            return 0.0
        
        balance = 1.0 - min(std_contrast / mean_contrast, 1.0)
        
        return balance
    
    def _analyze_broken_ink_quality(self, gray: np.ndarray) -> float:
        """Analyze quality of broken-ink gradient transitions"""
        # Compute gradient magnitude
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(gx**2 + gy**2)
        
        # Good broken-ink has smooth gradients (not too sharp)
        mean_grad = np.mean(gradient_mag)
        
        # Optimal range: 10-30 for 8-bit image
        if 10 <= mean_grad <= 30:
            return 1.0
        else:
            return max(0, 1.0 - abs(mean_grad - 20) / 20)
    
    def _analyze_element_facing(self, binary: np.ndarray) -> float:
        """Analyze if elements (leaves, branches) face each other"""
        # Find contours
        contours, _ = cv2.findContours(
            binary, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) < 2:
            return 0.5  # Neutral score if not enough elements
        
        # Compute centroids and orientations
        centroids = []
        orientations = []
        
        for contour in contours:
            M = cv2.moments(contour)
            if M['m00'] != 0:
                cx = M['m10'] / M['m00']
                cy = M['m01'] / M['m00']
                centroids.append((cx, cy))
                
                # Fit ellipse to get orientation
                if len(contour) >= 5:
                    ellipse = cv2.fitEllipse(contour)
                    angle = ellipse[2]
                    orientations.append(angle)
        
        if len(centroids) < 2:
            return 0.5
        
        # Check if elements "point" toward each other
        # Simplified: check if orientation vectors point inward
        # This is a complex geometric problem, so we use a heuristic
        
        # For now, return based on angle diversity
        if len(orientations) >= 2:
            angle_std = np.std(orientations)
            # Good diversity: std around 30-60 degrees
            if 30 <= angle_std <= 60:
                return 1.0
            else:
                return max(0, 1.0 - abs(angle_std - 45) / 45)
        
        return 0.5
    
    def _analyze_rhythm_flow(self, gray: np.ndarray) -> float:
        """Analyze visual rhythm and flow"""
        # Compute optical flow-like measure
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Compute flow coherence
        magnitude = np.sqrt(gx**2 + gy**2)
        direction = np.arctan2(gy, gx)
        
        # Good flow has consistent local directions
        # Use structure tensor
        Ixx = gx * gx
        Iyy = gy * gy
        Ixy = gx * gy
        
        # Average structure tensors in local windows
        kernel = np.ones((15, 15)) / 225
        sxx = cv2.filter2D(Ixx, -1, kernel)
        syy = cv2.filter2D(Iyy, -1, kernel)
        sxy = cv2.filter2D(Ixy, -1, kernel)
        
        # Coherence measure
        trace = sxx + syy
        det = sxx * syy - sxy * sxy
        
        # Avoid division by zero and negative sqrt
        discriminant = np.maximum((trace**2 - 4*det), 0) + 1e-6
        coherence = np.sqrt(discriminant) / np.maximum(trace, 1e-6)
        coherence = np.nan_to_num(coherence, nan=0.5)  # Replace NaN with neutral score
        
        mean_coherence = np.mean(coherence)
        
        # Normalize to 0-1
        flow_score = min(mean_coherence, 1.0)
        
        return flow_score
    
    def _create_stroke_heatmap(
        self, 
        img: np.ndarray, 
        metrics: StrokeMetrics,
        output_path: str
    ) -> None:
        """Create heatmap visualization for stroke quality"""
        # Create a simple overlay visualization
        # In production, would create more sophisticated heatmap
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        
        # Create colored overlay
        heatmap = cv2.applyColorMap(binary, cv2.COLORMAP_JET)
        
        # Blend with original
        overlay = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)
        
        # Add score text
        score_text = f"Stroke Score: {metrics.overall_score():.2f}"
        cv2.putText(
            overlay, score_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        
        cv2.imwrite(output_path, overlay)
    
    def _create_ink_heatmap(
        self, 
        img: np.ndarray, 
        metrics: InkMetrics,
        output_path: str
    ) -> None:
        """Create heatmap visualization for ink tones"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        inverted = 255 - gray
        
        # Create colored heatmap based on tone distribution
        heatmap = cv2.applyColorMap(inverted, cv2.COLORMAP_VIRIDIS)
        
        # Blend with original
        overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
        
        # Add score text
        score_text = f"Ink Score: {metrics.overall_score():.2f}"
        cv2.putText(
            overlay, score_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        
        cv2.imwrite(output_path, overlay)
    
    def _create_composition_heatmap(
        self, 
        img: np.ndarray, 
        metrics: CompositionMetrics,
        output_path: str
    ) -> None:
        """Create heatmap visualization for composition"""
        h, w = img.shape[:2]
        
        # Create overlay showing center of gravity
        overlay = img.copy()
        
        # Draw center point
        center_x = int(w / 2 + metrics.balance_offset[0] * w / 2)
        center_y = int(h / 2 + metrics.balance_offset[1] * h / 2)
        
        cv2.circle(overlay, (center_x, center_y), 10, (0, 0, 255), -1)
        cv2.circle(overlay, (w//2, h//2), 10, (0, 255, 0), 2)  # Ideal center
        
        # Add score text
        score_text = f"Composition Score: {metrics.overall_score():.2f}"
        void_text = f"Void Ratio: {metrics.void_ratio:.2f}"
        
        cv2.putText(
            overlay, score_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        cv2.putText(
            overlay, void_text, (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2
        )
        
        cv2.imwrite(output_path, overlay)


def test_visual_coach():
    """Test the Visual Coach Agent"""
    
    coach = VisualCoachAgent()
    
    print("=" * 60)
    print("Visual Coach Agent Test")
    print("=" * 60)
    
    # Create a sample test image
    test_img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    
    # Draw some simple strokes
    cv2.line(test_img, (100, 200), (500, 200), (50, 50, 50), 3)
    cv2.ellipse(test_img, (300, 300), (80, 40), 45, 0, 180, (100, 100, 100), 2)
    
    # Save test image
    test_path = "./test_student_work.png"
    cv2.imwrite(test_path, test_img)
    
    # Run critique
    critique = coach.generate_critique(
        student_image_path=test_path,
        lesson_rubric={
            "criteria": ["骨法用笔", "墨分五色", "虚实相生"]
        }
    )
    
    # Display results
    print("\n📊 Critique Results:")
    print(f"Overall Score: {critique['score']['overall']}")
    print(f"Strokes: {critique['score']['strokes']}")
    print(f"Ink: {critique['score']['ink']}")
    print(f"Composition: {critique['score']['composition']}")
    
    print("\n💡 Advice:")
    for advice in critique['advice']:
        print(f"\n- {advice['criterion']}")
        print(f"  Issue (ZH): {advice['issue_zh']}")
        print(f"  Issue (EN): {advice['issue_en']}")
        print(f"  Severity: {advice['severity']}")
    
    print(f"\n🎯 Next Recommended Drill: {critique['next_drill_id']}")
    print(f"\n🗺️  Heatmaps generated at:")
    for path in critique['heatmaps']:
        print(f"  - {path}")
    
    # Save critique to JSON
    output_json = "./test_critique.json"
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(critique, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    
    print(f"\n✓ Full critique saved to: {output_json}")


if __name__ == "__main__":
    # Install required packages
    print("Installing required packages...")
    import subprocess
    subprocess.run([
        "pip", "install", "opencv-python", "scipy", "pillow", 
        "--break-system-packages", "-q"
    ])
    
    # Run test
    test_visual_coach()
