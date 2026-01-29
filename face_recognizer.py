"""Module for face recognition using local processing."""

import face_recognition
import os
import pickle
import logging
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceRecognizer:
    """Handles face detection and recognition."""

    def __init__(self, faces_folder: str, unknown_faces_folder: str,
                 detection_model: str = "hog", tolerance: float = 0.6,
                 save_unknown: bool = True):
        """
        Initialize the face recognizer.

        Args:
            faces_folder: Path to folder with training faces (structure: faces/PersonName/*.jpg)
            unknown_faces_folder: Path to save unknown face crops
            detection_model: 'hog' (faster, CPU) or 'cnn' (more accurate, GPU)
            tolerance: How strict face matching should be (lower = more strict)
            save_unknown: Whether to save crops of unknown faces
        """
        self.faces_folder = faces_folder
        self.unknown_faces_folder = unknown_faces_folder
        self.detection_model = detection_model
        self.tolerance = tolerance
        self.save_unknown = save_unknown
        self.known_encodings: List[np.ndarray] = []
        self.known_names: List[str] = []
        self.encodings_file = os.path.join(faces_folder, "encodings.pkl")
        self.unknown_face_counter = 0

        # Create unknown faces folder if it doesn't exist
        if save_unknown and not os.path.exists(unknown_faces_folder):
            os.makedirs(unknown_faces_folder)

    def train(self, force_retrain: bool = False) -> bool:
        """
        Train the face recognizer on images in the faces folder.

        Args:
            force_retrain: If True, retrain even if encodings file exists

        Returns:
            True if training successful, False otherwise
        """
        # Check if we can load existing encodings
        if not force_retrain and os.path.exists(self.encodings_file):
            return self._load_encodings()

        if not os.path.exists(self.faces_folder):
            logger.warning(f"Faces folder not found: {self.faces_folder}")
            logger.warning("Face recognition will be disabled. Create the folder and add training photos.")
            return False

        logger.info(f"Training face recognizer from {self.faces_folder}...")
        self.known_encodings = []
        self.known_names = []

        person_count = 0
        image_count = 0

        # Walk through faces folder structure: faces/PersonName/*.jpg
        for person_name in os.listdir(self.faces_folder):
            person_path = os.path.join(self.faces_folder, person_name)

            # Skip files in root of faces folder
            if not os.path.isdir(person_path):
                continue

            person_found = False

            # Process all images for this person
            for image_file in os.listdir(person_path):
                if not any(image_file.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png']):
                    continue

                image_path = os.path.join(person_path, image_file)

                try:
                    # Load image and get face encodings
                    image = face_recognition.load_image_file(image_path)
                    encodings = face_recognition.face_encodings(image, model=self.detection_model)

                    if len(encodings) > 0:
                        # Use the first face found
                        self.known_encodings.append(encodings[0])
                        self.known_names.append(person_name)
                        image_count += 1
                        person_found = True
                        logger.debug(f"Learned face for {person_name} from {image_file}")
                    else:
                        logger.warning(f"No face found in {image_path}")

                except Exception as e:
                    logger.error(f"Error processing {image_path}: {e}")

            if person_found:
                person_count += 1

        if person_count > 0:
            logger.info(f"Training complete: {person_count} people, {image_count} reference images")
            self._save_encodings()
            return True
        else:
            logger.warning("No faces found for training. Face recognition disabled.")
            return False

    def _save_encodings(self):
        """Save trained encodings to disk."""
        try:
            with open(self.encodings_file, 'wb') as f:
                pickle.dump({
                    'encodings': self.known_encodings,
                    'names': self.known_names
                }, f)
            logger.info(f"Saved face encodings to {self.encodings_file}")
        except Exception as e:
            logger.error(f"Error saving encodings: {e}")

    def _load_encodings(self) -> bool:
        """Load trained encodings from disk."""
        try:
            with open(self.encodings_file, 'rb') as f:
                data = pickle.load(f)
                self.known_encodings = data['encodings']
                self.known_names = data['names']
            logger.info(f"Loaded {len(self.known_names)} face encodings from {self.encodings_file}")
            return True
        except Exception as e:
            logger.error(f"Error loading encodings: {e}")
            return False

    def recognize_faces(self, image_path: str) -> List[str]:
        """
        Recognize faces in an image.

        Args:
            image_path: Path to the image file

        Returns:
            List of recognized names (may include 'Unknown' for unrecognized faces)
        """
        if len(self.known_encodings) == 0:
            logger.debug("No trained faces available")
            return []

        try:
            # Load image
            image = face_recognition.load_image_file(image_path)

            # Find faces
            face_locations = face_recognition.face_locations(image, model=self.detection_model)
            face_encodings = face_recognition.face_encodings(image, face_locations)

            if len(face_encodings) == 0:
                return []

            recognized_names = []

            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known faces
                matches = face_recognition.compare_faces(
                    self.known_encodings, face_encoding, tolerance=self.tolerance
                )

                name = None

                # Find best match
                if True in matches:
                    # Calculate face distances
                    face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)

                    if matches[best_match_index]:
                        name = self.known_names[best_match_index]

                if name:
                    recognized_names.append(name)
                else:
                    # Save unknown face if configured
                    if self.save_unknown:
                        self._save_unknown_face(image, face_location, image_path)

            # Return unique names sorted alphabetically
            return sorted(list(set(recognized_names)))

        except Exception as e:
            logger.error(f"Error recognizing faces in {image_path}: {e}")
            return []

    def _save_unknown_face(self, image: np.ndarray, face_location: Tuple,
                          source_image_path: str):
        """Save a crop of an unknown face for later identification."""
        try:
            top, right, bottom, left = face_location

            # Extract face
            face_image = image[top:bottom, left:right]

            # Convert to PIL Image
            pil_image = Image.fromarray(face_image)

            # Generate filename
            source_filename = os.path.basename(source_image_path)
            source_name = os.path.splitext(source_filename)[0]
            unknown_filename = f"unknown_{self.unknown_face_counter:04d}_{source_name}.jpg"
            unknown_path = os.path.join(self.unknown_faces_folder, unknown_filename)

            # Save
            pil_image.save(unknown_path)
            self.unknown_face_counter += 1

            logger.debug(f"Saved unknown face to {unknown_path}")

        except Exception as e:
            logger.error(f"Error saving unknown face: {e}")

    def is_trained(self) -> bool:
        """Check if the recognizer has been trained."""
        return len(self.known_encodings) > 0
