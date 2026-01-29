# Photo Organizer

Automatically organize photos from your phone into structured folders by year and trips. Recognizes faces, detects food packages, and extracts nutrition information - all processing done locally on your PC.

## Features

- **Automatic Trip Detection**: Groups photos by GPS location and time
- **Face Recognition**: Names files based on recognized people (runs locally)
- **Food Package Detection**: Identifies food photos via barcodes and nutrition labels
- **UPC Extraction**: Reads barcode numbers for database entry
- **Nutrition Facts Extraction**: OCR extracts nutrition information to JSON
- **Smart File Naming**: Files named as `YYYYMMDD_Name1_Name2_etc.jpg`
- **Privacy-First**: All processing runs on your PC, no cloud APIs required

## Installation

### Prerequisites

1. **Python 3.8 or higher**

2. **System Dependencies**:

   **Ubuntu/Debian**:
   ```bash
   sudo apt-get update
   sudo apt-get install -y \
       python3-dev \
       python3-pip \
       build-essential \
       cmake \
       libopencv-dev \
       tesseract-ocr \
       libzbar0
   ```

   **macOS**:
   ```bash
   brew install cmake tesseract zbar
   ```

   **Windows**:
   - Install Visual Studio Build Tools
   - Install Tesseract OCR from https://github.com/UB-Mannheim/tesseract/wiki
   - Install CMake from https://cmake.org/download/

### Python Dependencies

```bash
# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install Python packages
pip install -r requirements.txt
```

**Note**: Installing `dlib` (required for face recognition) may take several minutes as it compiles from source.

## Setup

### 1. Configure Settings

Edit `config.yaml` to set your folders and preferences:

```yaml
# Source folder containing photos from your phone
source_folder: "/path/to/your/download/folder"

# Destination folder where organized photos will be stored
destination_folder: "/path/to/organized/photos"

# Folder containing reference photos for face recognition
faces_folder: "./faces"

# Folder where unknown faces will be saved
unknown_faces_folder: "./unknown_faces"
```

### 2. Train Face Recognition

Create a folder structure for people you want to recognize:

```
faces/
├── John/
│   ├── photo1.jpg
│   ├── photo2.jpg
│   └── photo3.jpg
├── Mary/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Alice/
    └── photo1.jpg
```

**Tips**:
- Use 3-5 photos per person showing different angles and lighting
- Photos should clearly show the person's face
- Name the folders with the exact name you want in filenames

The program will automatically train on these photos the first time you run it.

## Usage

### Basic Usage

```bash
python main.py
```

### With Custom Config

```bash
python main.py --config /path/to/config.yaml
```

### Force Retrain Face Recognition

```bash
python main.py --retrain-faces
```

## Output Structure

After processing, your photos will be organized like this:

```
organized_photos/
├── Foods/
│   ├── 20250615_UPC_012345678901.jpg
│   ├── 20250615_UPC_012345678901_nutrition.json
│   └── 20250720_Food_001.jpg
├── 2024/
│   ├── 20241225_John_Mary.jpg
│   └── 20241231_NoFaces.jpg
└── 2025/
    ├── Trip_2025-06-15_to_2025-06-22/
    │   ├── 20250615_John_Mary_001.jpg
    │   ├── 20250615_John_Mary_002.jpg
    │   └── 20250618_Alice_001.jpg
    ├── Trip_2025-08-01_to_2025-08-05/
    │   └── 20250801_John_001.jpg
    └── 20250512_NoFaces.jpg
```

### Filename Format

- **With recognized faces**: `YYYYMMDD_Name1_Name2_003.jpg`
- **No faces detected**: `YYYYMMDD_NoFaces.jpg`
- **Food packages**: `YYYYMMDD_UPC_012345678901.jpg`
- **Duplicates**: Sequence number added (001, 002, etc.)

## How It Works

### Trip Detection

1. Extracts GPS coordinates from photo EXIF data
2. Clusters photos by geographic location (configurable radius)
3. Splits clusters by time gaps (configurable max days)
4. Creates trip folders with date ranges

### Face Recognition

1. Loads reference photos from `faces/` folder
2. Trains face recognition model (saved to `faces/encodings.pkl`)
3. For each photo:
   - Detects faces
   - Matches against known faces
   - Saves unrecognized faces to `unknown_faces/` for later training
4. Generates filename with recognized names

### Food Package Detection

1. Scans for barcodes (UPC, EAN, etc.)
2. Performs OCR to find nutrition facts labels
3. Extracts nutrition values (calories, fat, protein, etc.)
4. Saves data to JSON for database import

## Configuration Options

### Trip Detection

```yaml
trip_detection:
  location_radius_km: 50        # Max distance for same location
  min_photos_per_trip: 5        # Min photos to form a trip
  max_days_gap: 3               # Max days between photos in trip
```

### Face Recognition

```yaml
face_recognition:
  detection_model: "hog"        # 'hog' (CPU, faster) or 'cnn' (GPU, more accurate)
  tolerance: 0.6                # Lower = stricter matching (0.0-1.0)
  save_unknown_faces: true      # Save crops of unknown faces
```

### Food Detection

```yaml
food_detection:
  detect_barcodes: true
  detect_nutrition_facts: true
  nutrition_output_format: "json"
  ocr_confidence_threshold: 0.5
```

### File Handling

```yaml
file_handling:
  operation: "move"             # 'move' or 'copy'
  supported_extensions:
    - .jpg
    - .jpeg
    - .png
    - .heic
    - .heif
```

## Training Tips

### Adding New People

1. Add a new folder under `faces/` with the person's name
2. Add 3-5 clear photos of their face
3. Run with `--retrain-faces` flag or delete `faces/encodings.pkl`

### Identifying Unknown Faces

1. Check `unknown_faces/` folder after running
2. Identify the people in the saved face crops
3. Move or copy those images to appropriate `faces/PersonName/` folders
4. Retrain: `python main.py --retrain-faces`

## Nutrition Data Format

Food package photos generate JSON files with this structure:

```json
{
  "is_food_package": true,
  "upc_code": "012345678901",
  "barcode_type": "UPCA",
  "has_nutrition_label": true,
  "nutrition_facts": {
    "serving_size": "1 cup (240ml)",
    "calories": "150",
    "total_fat": "8g",
    "saturated_fat": "5g",
    "cholesterol": "30mg",
    "sodium": "125mg",
    "total_carbohydrate": "17g",
    "sugars": "12g",
    "protein": "8g"
  }
}
```

This format is ready for database import.

## Troubleshooting

### Face Recognition Not Working

- Make sure you have training photos in `faces/PersonName/` folders
- Check logs for "Training complete" message
- Try adjusting `tolerance` in config (higher = more lenient)
- Ensure training photos have clear, frontal faces

### No GPS Data Found

- Some phones don't embed GPS in photos by default
- Check your phone's camera settings
- Photos without GPS will be organized by year only (no trip folders)

### Barcode Detection Failing

- Ensure barcode is clearly visible and in focus
- Try better lighting conditions
- Some barcode types may not be supported

### Slow Processing

- Face recognition with 'cnn' model is slower but more accurate
- Switch to 'hog' model in config for faster processing
- Consider processing photos in batches

## Performance

All processing runs locally on your PC:
- **Face recognition**: ~0.5-2 seconds per photo (depending on model)
- **Barcode detection**: ~0.1-0.5 seconds per photo
- **OCR for nutrition facts**: ~1-3 seconds per photo

No API calls, no cloud processing, complete privacy.

## License

This project is provided as-is for personal use.

## Credits

Built with:
- [face_recognition](https://github.com/ageitgey/face_recognition) - Face detection and recognition
- [pyzbar](https://github.com/NaturalHistoryMuseum/pyzbar) - Barcode reading
- [pytesseract](https://github.com/madmaze/pytesseract) - OCR
- [Pillow](https://python-pillow.org/) - Image processing
- [scikit-learn](https://scikit-learn.org/) - Clustering algorithms
