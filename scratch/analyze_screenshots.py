import os
from PIL import Image

screenshots = [
    "Template/Screenshot (65).png",
    "Template/Screenshot (66).png",
    "Template/Screenshot (67).png",
    "Template/Screenshot (68).png",
    "Template/Screenshot (69).png",
]

for s in screenshots:
    if os.path.exists(s):
        try:
            im = Image.open(s)
            print(f"{s}: size={im.size}, mode={im.mode}")
        except Exception as e:
            print(f"{s}: failed to open - {e}")
    else:
        print(f"{s}: does not exist")
