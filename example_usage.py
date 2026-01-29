#!/usr/bin/env python3
"""
Example usage of the Photo Organizer components.
This demonstrates how to use individual modules programmatically.
"""

from exif_reader import extract_metadata
from face_recognizer import FaceRecognizer
from food_detector import FoodDetector
from trip_organizer import TripOrganizer

# Example 1: Extract metadata from a single photo
def example_metadata():
    """Extract and display metadata from a photo."""
    photo_path = "/path/to/your/photo.jpg"

    metadata = extract_metadata(photo_path)

    print(f"Photo: {metadata.filename}")
    print(f"Date taken: {metadata.timestamp}")
    if metadata.has_gps:
        print(f"Location: {metadata.latitude}, {metadata.longitude}")
    else:
        print("No GPS data")


# Example 2: Recognize faces in a photo
def example_face_recognition():
    """Train and use face recognizer."""
    # Initialize
    recognizer = FaceRecognizer(
        faces_folder="./faces",
        unknown_faces_folder="./unknown_faces",
        detection_model="hog",  # Use 'cnn' for better accuracy with GPU
        tolerance=0.6
    )

    # Train on reference photos
    if recognizer.train():
        # Recognize faces in a photo
        photo_path = "/path/to/your/photo.jpg"
        names = recognizer.recognize_faces(photo_path)

        if names:
            print(f"Recognized: {', '.join(names)}")
        else:
            print("No faces recognized")


# Example 3: Detect food packages
def example_food_detection():
    """Detect barcodes and nutrition facts."""
    detector = FoodDetector(
        detect_barcodes=True,
        detect_nutrition=True,
        confidence_threshold=0.5
    )

    photo_path = "/path/to/food/photo.jpg"
    info = detector.analyze_image(photo_path)

    if info.is_food_package:
        print("Food package detected!")
        if info.upc_code:
            print(f"UPC: {info.upc_code}")
        if info.nutrition_facts:
            print(f"Nutrition facts: {info.nutrition_facts}")
    else:
        print("Not a food package")


# Example 4: Organize photos into trips
def example_trip_organization():
    """Organize photos by location and time."""
    from exif_reader import get_image_files, extract_metadata

    # Get all photos
    photo_folder = "/path/to/your/photos"
    image_files = get_image_files(photo_folder, ['.jpg', '.jpeg', '.png'])

    # Extract metadata
    photos_metadata = [extract_metadata(f) for f in image_files]

    # Organize into trips
    organizer = TripOrganizer(
        location_radius_km=50,
        min_photos_per_trip=5,
        max_days_gap=3
    )

    trips, unclustered = organizer.organize_into_trips(photos_metadata)

    print(f"Found {len(trips)} trips")
    for trip in trips:
        print(f"  {trip.get_folder_name()}: {len(trip.photos)} photos")
    print(f"{len(unclustered)} photos not in trips")


if __name__ == '__main__':
    print("Photo Organizer - Example Usage")
    print("================================")
    print("")
    print("Uncomment the examples you want to run:")
    print("")

    # Uncomment to run examples:
    # example_metadata()
    # example_face_recognition()
    # example_food_detection()
    # example_trip_organization()
