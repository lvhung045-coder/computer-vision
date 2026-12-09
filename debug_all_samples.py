from PIL import Image
import numpy as np
from src.pipeline import VietnameseLicensePlatePipeline
import glob, os

pipeline = VietnameseLicensePlatePipeline(
    classifier_type="pytorch",
    classifier_weights="models/plate_char_cnn.pth",
    yolo_weights="models/best.pt"
)

for f in sorted(glob.glob("data/samples/*.jpg")):
    fname = os.path.basename(f)
    try:
        img = np.array(Image.open(f))
        res = pipeline.process_image(img)
        for r in res:
            print(f"{fname:40s}  raw={r['raw_text']:12s}  fmt={r['formatted_text']}")
    except Exception as e:
        print(f"{fname}: ERROR {e}")
