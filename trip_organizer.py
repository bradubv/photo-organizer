"""Module for organizing photos into trips based on GPS location clustering."""

from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import numpy as np
from sklearn.cluster import DBSCAN
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Trip:
    """Represents a trip with photos."""

    def __init__(self, trip_id: int):
        self.trip_id = trip_id
        self.photos: List = []  # List of PhotoMetadata objects
        self.start_date: datetime = None
        self.end_date: datetime = None
        self.center_lat: float = 0.0
        self.center_lon: float = 0.0

    def add_photo(self, photo_metadata):
        """Add a photo to this trip."""
        self.photos.append(photo_metadata)

        # Update date range
        if photo_metadata.timestamp:
            if self.start_date is None or photo_metadata.timestamp < self.start_date:
                self.start_date = photo_metadata.timestamp
            if self.end_date is None or photo_metadata.timestamp > self.end_date:
                self.end_date = photo_metadata.timestamp

    def calculate_center(self):
        """Calculate the geographic center of the trip."""
        if not self.photos:
            return

        lats = [p.latitude for p in self.photos if p.has_gps]
        lons = [p.longitude for p in self.photos if p.has_gps]

        if lats and lons:
            self.center_lat = np.mean(lats)
            self.center_lon = np.mean(lons)

    def get_folder_name(self) -> str:
        """Generate a folder name for this trip."""
        if self.start_date and self.end_date:
            if self.start_date.date() == self.end_date.date():
                return f"Trip_{self.start_date.strftime('%Y-%m-%d')}"
            else:
                return f"Trip_{self.start_date.strftime('%Y-%m-%d')}_to_{self.end_date.strftime('%Y-%m-%d')}"
        return f"Trip_{self.trip_id}"

    def __repr__(self):
        return (f"Trip(id={self.trip_id}, photos={len(self.photos)}, "
                f"dates={self.start_date} to {self.end_date})")


class TripOrganizer:
    """Organizes photos into trips based on GPS clustering."""

    def __init__(self, location_radius_km: float = 50,
                 min_photos_per_trip: int = 5,
                 max_days_gap: int = 3):
        """
        Initialize the trip organizer.

        Args:
            location_radius_km: Maximum distance in km to consider same location
            min_photos_per_trip: Minimum photos to form a trip
            max_days_gap: Maximum days between photos in same trip
        """
        self.location_radius_km = location_radius_km
        self.min_photos_per_trip = min_photos_per_trip
        self.max_days_gap = max_days_gap

    def organize_into_trips(self, photos_with_metadata: List) -> Tuple[List[Trip], List]:
        """
        Organize photos into trips based on GPS clustering.

        Args:
            photos_with_metadata: List of PhotoMetadata objects

        Returns:
            Tuple of (list of Trip objects, list of unclustered photos)
        """
        # Separate photos with and without GPS
        photos_with_gps = [p for p in photos_with_metadata if p.has_gps and p.timestamp]
        photos_without_gps = [p for p in photos_with_metadata if not p.has_gps]

        if not photos_with_gps:
            logger.info("No photos with GPS data found")
            return [], photos_with_metadata

        # Sort by timestamp
        photos_with_gps.sort(key=lambda p: p.timestamp)

        # Perform clustering
        trips = self._cluster_photos(photos_with_gps)

        # Filter out trips with too few photos
        valid_trips = [t for t in trips if len(t.photos) >= self.min_photos_per_trip]
        small_trips = [t for t in trips if len(t.photos) < self.min_photos_per_trip]

        # Photos from small trips go back to unclustered
        unclustered = photos_without_gps
        for trip in small_trips:
            unclustered.extend(trip.photos)

        logger.info(f"Organized photos into {len(valid_trips)} trips")
        logger.info(f"{len(unclustered)} photos not assigned to trips")

        return valid_trips, unclustered

    def _cluster_photos(self, photos: List) -> List[Trip]:
        """
        Cluster photos based on GPS coordinates and time.

        Args:
            photos: List of PhotoMetadata objects with GPS

        Returns:
            List of Trip objects
        """
        if not photos:
            return []

        # Prepare coordinate data
        coords = np.array([[p.latitude, p.longitude] for p in photos])

        # Convert location_radius_km to degrees (rough approximation)
        # 1 degree latitude ≈ 111 km
        epsilon_degrees = self.location_radius_km / 111.0

        # Perform DBSCAN clustering
        db = DBSCAN(eps=epsilon_degrees, min_samples=1, metric='euclidean')
        cluster_labels = db.fit_predict(coords)

        # Group photos by cluster
        clusters: Dict[int, List] = {}
        for photo, label in zip(photos, cluster_labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(photo)

        # Split clusters by time gaps
        trips = []
        trip_id = 0

        for cluster_photos in clusters.values():
            # Sort by timestamp
            cluster_photos.sort(key=lambda p: p.timestamp)

            # Split by time gaps
            current_trip = Trip(trip_id)
            trip_id += 1

            for photo in cluster_photos:
                if current_trip.photos:
                    last_photo = current_trip.photos[-1]
                    time_gap = photo.timestamp - last_photo.timestamp

                    # If gap is too large, start a new trip
                    if time_gap > timedelta(days=self.max_days_gap):
                        current_trip.calculate_center()
                        trips.append(current_trip)
                        current_trip = Trip(trip_id)
                        trip_id += 1

                current_trip.add_photo(photo)

            # Add the last trip
            if current_trip.photos:
                current_trip.calculate_center()
                trips.append(current_trip)

        return trips
