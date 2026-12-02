For some reason no one had made something for python to be able to convert rgb to relative oklch, so I got Codex to make this one 

This takes a python array for an rgb image and converts to relative oklch

Lightness scales between 0 and 1, chroma between 0 and 1 (0% to 100%) and hue scales between 0 and 360

In QGIS run the below

```python
import subprocess
from PIL import Image
import numpy as np
from pathlib import Path

packageName = "git+https://github.com/RobWilsonTas/RGB_To_Relative_Oklch.git"
qgisPython = str(Path(QgsApplication.prefixPath()).parent.parent) + r"\apps\Python312\python.exe"
subprocess.run([qgisPython, "-m", "pip", "install", packageName])

imagePath = r"C:\Temp\myImage.jpg"
image = Image.open(imagePath).convert("RGB")
rgbArray = np.asarray(image)

from RGBToRelativeOklch import rgbToRelativeOklch, relativeOklchToRgb
relativeOklchArray = rgbToRelativeOklch(rgbArray)
newRgbArray = relativeOklchToRgb(relativeOklchArray)
```
