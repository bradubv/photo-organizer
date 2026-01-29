"""Module for detecting food packages via barcodes and nutrition facts."""

import cv2
import numpy as np
from pyzbar import pyzbar
import pytesseract
from PIL import Image
import re
import json
import logging
from typing import Optional, Dict, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FoodPackageInfo:
    """Container for food package information."""

    def __init__(self):
        self.is_food_package = False
        self.upc_code: Optional[str] = None
        self.barcode_type: Optional[str] = None
        self.nutrition_facts: Dict[str, str] = {}
        self.has_nutrition_label = False

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'is_food_package': self.is_food_package,
            'upc_code': self.upc_code,
            'barcode_type': self.barcode_type,
            'has_nutrition_label': self.has_nutrition_label,
            'nutrition_facts': self.nutrition_facts
        }


class FoodDetector:
    """Detects food packages and extracts UPC and nutrition information."""

    def __init__(self, detect_barcodes: bool = True,
                 detect_nutrition: bool = True,
                 confidence_threshold: float = 0.5):
        """
        Initialize the food detector.

        Args:
            detect_barcodes: Whether to detect barcodes
            detect_nutrition: Whether to detect nutrition facts
            confidence_threshold: Minimum confidence for OCR results
        """
        self.detect_barcodes = detect_barcodes
        self.detect_nutrition = detect_nutrition
        self.confidence_threshold = confidence_threshold

    def analyze_image(self, image_path: str) -> FoodPackageInfo:
        """
        Analyze an image for food package indicators.

        Args:
            image_path: Path to the image file

        Returns:
            FoodPackageInfo object with detection results
        """
        info = FoodPackageInfo()

        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Could not load image: {image_path}")
                return info

            # Detect barcodes
            if self.detect_barcodes:
                barcode_info = self._detect_barcode(image)
                if barcode_info:
                    info.upc_code, info.barcode_type = barcode_info
                    info.is_food_package = True

            # Detect nutrition facts
            if self.detect_nutrition:
                nutrition_data = self._detect_nutrition_facts(image)
                if nutrition_data:
                    info.nutrition_facts = nutrition_data
                    info.has_nutrition_label = True
                    info.is_food_package = True

        except Exception as e:
            logger.error(f"Error analyzing image {image_path}: {e}")

        return info

    def _detect_barcode(self, image: np.ndarray) -> Optional[Tuple[str, str]]:
        """
        Detect barcodes in the image.

        Args:
            image: OpenCV image array

        Returns:
            Tuple of (barcode_data, barcode_type) or None
        """
        try:
            # Decode barcodes
            barcodes = pyzbar.decode(image)

            for barcode in barcodes:
                barcode_data = barcode.data.decode('utf-8')
                barcode_type = barcode.type

                # UPC codes are typically UPC-A (12 digits) or UPC-E (8 digits)
                # EAN codes are also common (13 digits)
                if barcode_type in ['EAN13', 'EAN8', 'UPCA', 'UPCE', 'CODE128', 'CODE39']:
                    logger.info(f"Detected {barcode_type}: {barcode_data}")
                    return (barcode_data, barcode_type)

        except Exception as e:
            logger.debug(f"Error detecting barcode: {e}")

        return None

    def _detect_nutrition_facts(self, image: np.ndarray) -> Optional[Dict[str, str]]:
        """
        Detect and extract nutrition facts from the image.

        Args:
            image: OpenCV image array

        Returns:
            Dictionary of nutrition information or None
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Apply preprocessing to improve OCR
            # Increase contrast
            gray = cv2.convertScaleAbs(gray, alpha=1.5, beta=0)

            # Apply adaptive thresholding
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )

            # Perform OCR
            text = pytesseract.image_to_string(thresh)

            # Check for nutrition facts indicators
            nutrition_keywords = [
                'nutrition facts', 'nutritional information', 'valeur nutritive',
                'serving size', 'servings per container', 'calories',
                'total fat', 'saturated fat', 'cholesterol', 'sodium',
                'total carbohydrate', 'dietary fiber', 'sugars', 'protein'
            ]

            text_lower = text.lower()
            if any(keyword in text_lower for keyword in nutrition_keywords):
                logger.info("Detected nutrition facts label")

                # Extract nutrition information
                nutrition_data = self._extract_nutrition_values(text)
                return nutrition_data if nutrition_data else {'detected': 'true'}

        except Exception as e:
            logger.debug(f"Error detecting nutrition facts: {e}")

        return None

    def _extract_nutrition_values(self, text: str) -> Dict[str, str]:
        """
        Extract specific nutrition values from OCR text.

        Args:
            text: OCR text from image

        Returns:
            Dictionary of nutrition values
        """
        nutrition_data = {}

        # Common patterns for nutrition facts
        patterns = {
            'serving_size': r'serving size[:\s]+([^\n]+)',
            'servings_per_container': r'servings per container[:\s]+(\d+)',
            'calories': r'calories[:\s]+(\d+)',
            'total_fat': r'total fat[:\s]+(\d+\.?\d*\s*g)',
            'saturated_fat': r'saturated fat[:\s]+(\d+\.?\d*\s*g)',
            'trans_fat': r'trans fat[:\s]+(\d+\.?\d*\s*g)',
            'cholesterol': r'cholesterol[:\s]+(\d+\.?\d*\s*mg)',
            'sodium': r'sodium[:\s]+(\d+\.?\d*\s*mg)',
            'total_carbohydrate': r'total carbohydrate[:\s]+(\d+\.?\d*\s*g)',
            'dietary_fiber': r'dietary fiber[:\s]+(\d+\.?\d*\s*g)',
            'sugars': r'(?:total )?sugars[:\s]+(\d+\.?\d*\s*g)',
            'protein': r'protein[:\s]+(\d+\.?\d*\s*g)',
        }

        text_lower = text.lower()

        for key, pattern in patterns.items():
            match = re.search(pattern, text_lower)
            if match:
                nutrition_data[key] = match.group(1).strip()

        return nutrition_data

    def save_nutrition_data(self, image_path: str, info: FoodPackageInfo,
                           output_format: str = 'json'):
        """
        Save nutrition data to a file.

        Args:
            image_path: Path to the original image
            info: FoodPackageInfo object
            output_format: Output format ('json' or 'csv')
        """
        if not info.is_food_package:
            return

        import os
        base_name = os.path.splitext(os.path.basename(image_path))[0]

        if output_format == 'json':
            output_path = os.path.join(
                os.path.dirname(image_path),
                f"{base_name}_nutrition.json"
            )
            try:
                with open(output_path, 'w') as f:
                    json.dump(info.to_dict(), f, indent=2)
                logger.info(f"Saved nutrition data to {output_path}")
            except Exception as e:
                logger.error(f"Error saving nutrition data: {e}")
        elif output_format == 'csv':
            # CSV output could be implemented here
            pass
