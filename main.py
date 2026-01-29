#!/usr/bin/env python3
"""
Photo Organizer - Automatically organize photos by year, trips, and food packages.
Recognizes faces and names files accordingly.
"""

import os
import sys
import yaml
import argparse
import shutil
import logging
from pathlib import Path
from collections import defaultdict

from exif_reader import extract_metadata, get_image_files
from face_recognizer import FaceRecognizer
from food_detector import FoodDetector
from trip_organizer import TripOrganizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PhotoOrganizer:
    """Main orchestrator for photo organization."""

    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the photo organizer with configuration."""
        self.config = self._load_config(config_path)
        self.face_recognizer = None
        self.food_detector = None
        self.trip_organizer = None
        self.filename_counters = defaultdict(int)

    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {config_path}")
            return config
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            sys.exit(1)

    def initialize(self):
        """Initialize all components."""
        logger.info("Initializing photo organizer...")

        # Initialize face recognizer
        face_config = self.config.get('face_recognition', {})
        self.face_recognizer = FaceRecognizer(
            faces_folder=self.config['faces_folder'],
            unknown_faces_folder=self.config['unknown_faces_folder'],
            detection_model=face_config.get('detection_model', 'hog'),
            tolerance=face_config.get('tolerance', 0.6),
            save_unknown=face_config.get('save_unknown_faces', True)
        )

        # Train face recognizer
        logger.info("Training face recognizer...")
        if not self.face_recognizer.train():
            logger.warning("Face recognition will be disabled")

        # Initialize food detector
        food_config = self.config.get('food_detection', {})
        self.food_detector = FoodDetector(
            detect_barcodes=food_config.get('detect_barcodes', True),
            detect_nutrition=food_config.get('detect_nutrition_facts', True),
            confidence_threshold=food_config.get('ocr_confidence_threshold', 0.5)
        )

        # Initialize trip organizer
        trip_config = self.config.get('trip_detection', {})
        self.trip_organizer = TripOrganizer(
            location_radius_km=trip_config.get('location_radius_km', 50),
            min_photos_per_trip=trip_config.get('min_photos_per_trip', 5),
            max_days_gap=trip_config.get('max_days_gap', 3)
        )

        logger.info("Initialization complete")

    def process_photos(self):
        """Main processing pipeline."""
        source_folder = self.config['source_folder']
        dest_folder = self.config['destination_folder']

        logger.info(f"Processing photos from {source_folder}")

        # Get all image files
        extensions = self.config['file_handling']['supported_extensions']
        image_files = get_image_files(source_folder, extensions)

        if not image_files:
            logger.warning(f"No image files found in {source_folder}")
            return

        logger.info(f"Found {len(image_files)} images to process")

        # Extract metadata from all photos
        logger.info("Extracting metadata...")
        photos_metadata = []
        for img_path in image_files:
            metadata = extract_metadata(img_path)
            photos_metadata.append(metadata)

        # Separate food photos from regular photos
        logger.info("Detecting food packages...")
        food_photos = []
        regular_photos = []

        for metadata in photos_metadata:
            food_info = self.food_detector.analyze_image(metadata.filepath)
            if food_info.is_food_package:
                food_photos.append((metadata, food_info))
            else:
                regular_photos.append(metadata)

        logger.info(f"Found {len(food_photos)} food package photos")
        logger.info(f"Processing {len(regular_photos)} regular photos")

        # Process food photos
        self._process_food_photos(food_photos, dest_folder)

        # Organize regular photos into trips
        logger.info("Organizing photos into trips...")
        trips, unclustered_photos = self.trip_organizer.organize_into_trips(regular_photos)

        # Process trips
        for trip in trips:
            self._process_trip(trip, dest_folder)

        # Process unclustered photos (organize by year)
        self._process_unclustered_photos(unclustered_photos, dest_folder)

        logger.info("Photo organization complete!")

    def _process_food_photos(self, food_photos: list, dest_folder: str):
        """Process and organize food package photos."""
        if not food_photos:
            return

        foods_folder = os.path.join(dest_folder, "Foods")
        os.makedirs(foods_folder, exist_ok=True)

        for metadata, food_info in food_photos:
            # Generate filename
            date_str = metadata.timestamp.strftime(
                self.config['file_naming']['date_format']
            ) if metadata.timestamp else "Unknown"

            if food_info.upc_code:
                filename = f"{date_str}_UPC_{food_info.upc_code}"
            else:
                filename = f"{date_str}_Food"

            # Handle duplicates
            ext = os.path.splitext(metadata.filepath)[1]
            filename = self._get_unique_filename(foods_folder, filename, ext)

            # Copy or move file
            dest_path = os.path.join(foods_folder, filename)
            self._transfer_file(metadata.filepath, dest_path)

            # Save nutrition data
            if food_info.has_nutrition_label or food_info.upc_code:
                json_path = os.path.join(foods_folder, f"{os.path.splitext(filename)[0]}_nutrition.json")
                import json
                with open(json_path, 'w') as f:
                    json.dump(food_info.to_dict(), f, indent=2)

            logger.info(f"Processed food photo: {filename}")

    def _process_trip(self, trip, dest_folder: str):
        """Process photos in a trip."""
        if not trip.photos:
            return

        # Get year from trip start date
        year = trip.start_date.year if trip.start_date else "Unknown"
        year_folder = os.path.join(dest_folder, str(year))
        trip_folder = os.path.join(year_folder, trip.get_folder_name())
        os.makedirs(trip_folder, exist_ok=True)

        for metadata in trip.photos:
            filename = self._generate_filename(metadata)
            dest_path = os.path.join(trip_folder, filename)
            self._transfer_file(metadata.filepath, dest_path)

        logger.info(f"Processed trip: {trip.get_folder_name()} ({len(trip.photos)} photos)")

    def _process_unclustered_photos(self, photos: list, dest_folder: str):
        """Process photos that weren't assigned to trips."""
        if not photos:
            return

        logger.info(f"Processing {len(photos)} unclustered photos...")

        for metadata in photos:
            # Organize by year
            year = metadata.timestamp.year if metadata.timestamp else "Unknown"
            year_folder = os.path.join(dest_folder, str(year))
            os.makedirs(year_folder, exist_ok=True)

            filename = self._generate_filename(metadata)
            dest_path = os.path.join(year_folder, filename)
            self._transfer_file(metadata.filepath, dest_path)

        logger.info(f"Processed {len(photos)} unclustered photos")

    def _generate_filename(self, metadata) -> str:
        """Generate filename with date and recognized names."""
        # Get date
        date_str = metadata.timestamp.strftime(
            self.config['file_naming']['date_format']
        ) if metadata.timestamp else "Unknown"

        # Recognize faces
        names = []
        if self.face_recognizer and self.face_recognizer.is_trained():
            names = self.face_recognizer.recognize_faces(metadata.filepath)

        # Build filename
        name_separator = self.config['file_naming']['name_separator']

        if names:
            name_part = name_separator.join(names)
            filename = f"{date_str}{name_separator}{name_part}"
        else:
            no_faces_label = self.config['file_naming']['no_faces_label']
            filename = f"{date_str}{name_separator}{no_faces_label}"

        # Add extension
        ext = os.path.splitext(metadata.filepath)[1]

        # Handle duplicates
        parent_folder = os.path.dirname(metadata.filepath)
        filename = self._get_unique_filename(parent_folder, filename, ext, counter_key=filename)

        return filename

    def _get_unique_filename(self, folder: str, base_name: str, ext: str, counter_key: str = None) -> str:
        """Generate unique filename with sequence number if needed."""
        if counter_key is None:
            counter_key = base_name

        # Check if file exists
        test_path = os.path.join(folder, f"{base_name}{ext}")
        if not os.path.exists(test_path) and self.filename_counters[counter_key] == 0:
            return f"{base_name}{ext}"

        # Add sequence number
        self.filename_counters[counter_key] += 1
        seq_num = self.filename_counters[counter_key]
        return f"{base_name}_{seq_num:03d}{ext}"

    def _transfer_file(self, source: str, dest: str):
        """Copy or move file based on configuration."""
        operation = self.config['file_handling']['operation']

        try:
            if operation == 'move':
                shutil.move(source, dest)
            else:
                shutil.copy2(source, dest)
        except Exception as e:
            logger.error(f"Error transferring {source} to {dest}: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Organize photos by year, trips, and content"
    )
    parser.add_argument(
        '--config', '-c',
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    parser.add_argument(
        '--retrain-faces',
        action='store_true',
        help='Force retraining of face recognition model'
    )

    args = parser.parse_args()

    # Create organizer
    organizer = PhotoOrganizer(config_path=args.config)
    organizer.initialize()

    # Process photos
    organizer.process_photos()


if __name__ == '__main__':
    main()
