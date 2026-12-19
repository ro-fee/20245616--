from shapes import NAMES, ROOT, Image, load, np, predict, render

weights = load("shapes")
for angle in (15, 45, 75):
    images = np.stack([render(512, i, angle) for i in range(3)])
    scores = predict(images, weights)
    for index, row in enumerate(scores):
        k = int(row.argmax())
        print(angle, NAMES[index], "预测为", NAMES[k], round(float(row[k]), 3))
        image = Image.fromarray(images[index])
        image.resize((288, 288), Image.Resampling.NEAREST).save(
            ROOT / f"512_{angle}_{NAMES[index]}.png"
        )
