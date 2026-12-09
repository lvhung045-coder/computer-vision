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

p_sienna = r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015175042_35f615fa.jpg'
p_ford = r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015145211_f64079d7.jpg'

for name, path in [('Sienna', p_sienna), ('Ford', p_ford)]:
    im = np.array(Image.open(path))
    res = pipeline.process_image(im)
    print(f'=== {name} ===')
    for idx, r in enumerate(res):
        print('Detection', idx, 'box:', r.get('detection_box'), 'layout:', r.get('layout'), 'raw:', r.get('raw_text'), 'fmt:', r.get('formatted_text'))
        print('  raw chars:', r.get('raw_chars'))
        top_k = r.get('top_k_candidates', [])
        for ci, tk in enumerate(top_k):
            print(f'    char {ci}: {tk[:3]}')
