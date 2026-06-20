from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DOCTR_CONFIG = {
    'det_arch': 'fast_base',
    'reco_arch': 'crnn_mobilenet_v3_large',
    'detect_orientation': False,
    'assume_straight_pages': True,
    'disable_crop_orientation': True,
    'disable_page_orientation': True,
    'straighten_pages': False
}