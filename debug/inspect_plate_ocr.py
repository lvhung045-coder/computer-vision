import sys, os
sys.path.insert(0, os.path.abspath('.'))
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from src.plate_detector import PlateDetector
from src.plate_deskew import deskew_plate
from src.segmentation import (
    prepare_binary_plate,
    detect_plate_layout,
    connected_components_labeling,
    filter_character_candidates,
    sort_characters,
    extract_and_normalize_char
)
from src.char_classifier import VietPlateCNN, CHAR_CLASSES, CharacterRecognizer

detector = PlateDetector(yolo_weights_path='models/best.pt')
recognizer = CharacterRecognizer(model_type='pytorch', weights_path='models/plate_char_cnn.pth')

p = r'C:/Users/DELL/.gemini/antigravity/brain/ec48769f-86e4-4c7b-9021-78d70696130b/.user_uploaded/media_1795015198464_bab46b1d.jpg'
im = np.array(Image.open(p))
boxes = detector.detect_plates(im)
print('Detections:', len(boxes))

# We want the Cruze plate (around x=320, y=725, or whichever is larger)
cruze_box = max(boxes, key=lambda b: (b['bbox'][2]-b['bbox'][0]) * (b['bbox'][3]-b['bbox'][1]))
x1, y1, x2, y2 = cruze_box['bbox']
crop = im[y1:y2, x1:x2]
print('Cruze crop shape:', crop.shape)

deskewed, angle = deskew_plate(crop)
bin_img = prepare_binary_plate(deskewed)
layout = detect_plate_layout(bin_img.shape[:2], bin_img)
print('Layout:', layout, 'deskew angle:', angle)

labeled, stats = connected_components_labeling(bin_img)
cands = filter_character_candidates(stats, bin_img.shape[0], bin_img.shape[1], layout)
sorted_cands = sort_characters(cands, bin_img.shape[0], layout)
print('Candidate count:', len(sorted_cands))

os.makedirs('debug/chars', exist_ok=True)
for idx, c in enumerate(sorted_cands):
    char_sq = extract_and_normalize_char(bin_img, c['bbox'])
    Image.fromarray(char_sq).save(f'debug/chars/cruze_char_{idx}.png')
    probs, top_k = recognizer.predict_char_probs(char_sq, top_k=5)
    print(f'Char {idx} (bbox={c["bbox"]}): Top-5 = {top_k}')
