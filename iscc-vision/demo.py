"""运行 python demo.py 即可对比两种训练方式，无需重新训练。"""

import numpy as np

from experiment import cover, load, predict, scene

targets = ["正方体", "长方体"]
images = np.stack([scene(625), scene(660)])
masked = cover(images, 16)
for name in ("clean", "aug"):
    weights = load(name)
    scores = predict(masked, weights)
    for number, result in zip([625, 660], scores):
        print(name, number, "识别为", targets[result.argmax()], "得分", result.round(3))
