import sys, os
sys.path.insert(0, os.path.abspath('.'))
from PIL import Image
import numpy as np
from src.pipeline import VietnameseLicensePlatePipeline

pipeline = VietnameseLicensePlatePipeline(
    classifier_type='pytorch',
    classifier_weights='models/plate_char_cnn.pth',
    yolo_weights='models/best.pt'
)

files = [
    r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015132057_f22ccd87.jpg',
    r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015145211_f64079d7.jpg',
    r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015175042_35f615fa.jpg',
    r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015198464_bab46b1d.jpg'
]

for f in files:
    try:
        im = np.array(Image.open(f))
        res = pipeline.process_image(im)
        print('FILE:', os.path.basename(f))
        for r in res:
            print('  layout:', r.get('layout'), 'raw:', r.get('raw_text'), 'fmt:', r.get('formatted_text'))
            cd = [(c['char'], round(c['conf'], 2)) for c in r.get('char_details', [])]
            print('  chars:', cd)
    except Exception as e:
        import traceback
        traceback.print_exc()
