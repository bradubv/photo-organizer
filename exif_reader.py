"""Module for reading EXIF metadata from images."""

from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
from datetime import datetime
from typing import Optional, Tuple
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PhotoMetadata:
    """Container for photo metadata."""

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.filename = os.path.basename(filepath)
        self.timestamp: Optional[datetime] = None
        self.latitude: Optional[float] = None
        self.longitude: Optional[float] = None
        self.has_gps: bool = False

    def __repr__(self):
        return (f"PhotoMetadata(file={self.filename}, "
                f"timestamp={self.timestamp}, "
                f"gps=({self.latitude}, {self.longitude}))")


def _convert_to_degrees(value: tuple) -> float:
    """Convert GPS coordinates to degrees."""
    try:
        d = float(value[0])
        m = float(value[1])
        s = float(value[2])
        return d + (m / 60.0) + (s / 3600.0)
    except (ValueError, TypeError, IndexError):
        return 0.0


def _get_gps_coordinates(gps_info: dict) -> Optional[Tuple[float, float]]:
    """Extract latitude and longitude from GPS info."""
    try:
        lat = gps_info.get(2)  # GPSLatitude
        lat_ref = gps_info.get(1)  # GPSLatitudeRef
        lon = gps_info.get(4)  # GPSLongitude
        lon_ref = gps_info.get(3)  # GPSLongitudeRef

        if lat and lon and lat_ref and lon_ref:
            lat_value = _convert_to_degrees(lat)
            if lat_ref == 'S':
                lat_value = -lat_value

            lon_value = _convert_to_degrees(lon)
            if lon_ref == 'W':
                lon_value = -lon_value

            return (lat_value, lon_value)
    except Exception as e:
        logger.debug(f"Error parsing GPS coordinates: {e}")
    return None


def extract_metadata(image_path: str) -> PhotoMetadata:
    """
    Extract EXIF metadata from an image file.

    Args:
        image_path: Path to the image file

    Returns:
        PhotoMetadata object containing extracted information
    """
    metadata = PhotoMetadata(image_path)

    try:
        with Image.open(image_path) as image:
            exif_data = image.getexif()

            if not exif_data:
                logger.debug(f"No EXIF data found in {image_path}")
                # Fallback to file modification time
                mtime = os.path.getmtime(image_path)
                metadata.timestamp = datetime.fromtimestamp(mtime)
                return metadata

            # Extract timestamp and GPS info
            for tag_id, value in exif_data.items():
                tag = TAGS.get(tag_id, tag_id)

                if tag == "DateTimeOriginal":
                    try:
                        metadata.timestamp = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
                    except ValueError:
                        logger.debug(f"Could not parse DateTimeOriginal: {value}")
                elif tag == "DateTime" and metadata.timestamp is None:
                    try:
                        metadata.timestamp = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
                    except ValueError:
                        logger.debug(f"Could not parse DateTime: {value}")
                elif tag == "GPSInfo":
                    coords = _get_gps_coordinates(value)
                    if coords:
                        metadata.latitude, metadata.longitude = coords
                        metadata.has_gps = True

            # Fallback to file modification time if no EXIF timestamp
            if metadata.timestamp is None:
                mtime = os.path.getmtime(image_path)
                metadata.timestamp = datetime.fromtimestamp(mtime)
                logger.debug(f"Using file mtime for {image_path}")

    except Exception as e:
        logger.error(f"Error reading EXIF from {image_path}: {e}")
        # Use file modification time as last resort
        try:
            mtime = os.path.getmtime(image_path)
            metadata.timestamp = datetime.fromtimestamp(mtime)
        except:
            pass

    return metadata


def get_image_files(directory: str, extensions: list) -> list:
    """
    Get all image files from a directory recursively.

    Args:
        directory: Path to directory
        extensions: List of file extensions to include

    Returns:
        List of image file paths
    """
    image_files = []
    extensions_lower = [ext.lower() for ext in extensions]

    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in extensions_lower):
                image_files.append(os.path.join(root, file))

    return image_files
