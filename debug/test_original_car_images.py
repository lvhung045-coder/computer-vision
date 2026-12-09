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

test_dir = 'vietnam license plate 2.v2i.yolov8/test/images'

# The 4 test images from the user's screenshots:
targets = [
    ('Huế (75B-011.67)', 'xe-hue-binh-phuoc-2_jpg.rf.b033c0c5f9f2e532bc7b53697226780f.jpg'),
    ('Ford Ranger (29H-666.66)', 'xh-huanhoahong-181122-220221120222429-7087320_jpg.rf.871c6a44d20fc76b0d643d96090d40f2.jpg'),
    ('Rolls Royce (29A-999.99)', 'xd13-09433695-1692256028718-16922560288271292615748-0-0-442-707-crop-169225605224034961297_webp.rf.05ec44741cd06cf0e1844ebb799d39a1.jpg'),
    ('Toyota Sienna (51H-999.99)', 'otobiensaigonnguquy92-1634837453_jpg.rf.157ceff6fee3496640ed4b97237bdaa5.jpg'),
    ('Chevrolet Cruze (93A-166.61)', 'dich-vu-doi-bien-so-xe-27-04-2021_webp.rf.0a7bdd45eaa69ed773073e966d66490e.jpg'),
]

for label, fname in targets:
    fpath = os.path.join(test_dir, fname)
    if not os.path.exists(fpath):
        print(f'{label}: File not found {fname}')
        continue
    im = np.array(Image.open(fpath))
    res = pipeline.process_image(im)
    print(f'=== {label} ===')
    for idx, r in enumerate(res):
        print(f'  Box {idx}: box={r.get("detection_box")}, layout={r.get("layout")}, raw={r.get("raw_text")}, fmt={r.get("formatted_text")}, prov={r.get("province")}')
        print(f'  Chars: {r.get("raw_chars")}')
