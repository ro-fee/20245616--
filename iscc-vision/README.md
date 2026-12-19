# ISCC 复合智能体小车 · 任务卡与 RGB 物体识别

给定一幅画面，程序读出任务卡，为每个候选物块输出形状、颜色、RGB 中位数、置信分数、边界框和中心。可按颜色筛选，遇到多个匹配或低分时保留候选但不选目标。可选输入对齐的深度图，计算相机坐标。

![整图识别示例](preview.jpg)

图中一号卡指定正方体，演示另给出绿色条件。左边是绿色长方体，右边是蓝色正方体，中间的绿色正方体同时满足两个条件。白色十字表示框中心，RGB 为 (32, 127, 20)。

## 运行

使用 Python 3.12，进入本目录后运行。仓库包含四组模型权重，安装依赖后可离线演示，默认不启用摄像头。

```sh
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

演示输出在 output 下，包括 input.png、annotated.png 和 result.json。更改 --out 可分开保存每次运行的结果。未指定输入时，演示通过固定种子生成画面并给出请求颜色。处理用户图片时需自己指定所需的颜色，省略即只按形状选。

```sh
python run.py --image output/input.png --color green --out green
python run.py --image output/input.png --color blue --out blue
python run.py --image output/input.png --out ambiguous
python run.py --card card_view.png --image objects.png --color red
python run.py --image objects.png --task cylinder --roi 0 100 640 400
python run.py --video clip.avi --color green --frames 3 --limit 300
python run.py --camera 0 --task cuboid --color red --limit 100
```

- 两张已知卡分别对应 cube 和 cuboid。无卡时可用 --task 指定 cube、cuboid 或 cylinder，圆柱体是扩展识别类别。若指定的任务与画面中的卡片冲突，暂不输出目标。
- 可选颜色 red、green、blue。输入 OpenCV BGR 图像，输出 RGB 顺序。仅处理分离的高饱和度红、绿、蓝色块，建议背景使用灰色或橙色，避开同色背景和强反光。--roi 只限制物块检测，卡片仍从整幅图读取。框采用左闭右开像素坐标。
- 本地视频或显式选择的摄像头输出 annotated.avi 和 frames.jsonl，默认最多 300 帧。三帧形状、颜色相同且相邻帧中心移动不超过画宽的 4% 才确认。已确认的卡片任务可短暂跨画面保留，计时窗口 150 帧（含确认帧）。换任务时重置 Sequence。录像与结果只写在本地。
- selected 表示选中了一个视觉候选。need_card、conflicting_cards、missing、ambiguous、uncertain、bad_depth、confirming 分别表示等待卡片、任务冲突、无匹配、多候选、分数不足、深度无效、等待连续帧。此时 target 为空。

## 深度与相机坐标

```sh
python run.py --image frame.png --depth depth.png --intrinsics 510 510 320 200 --task cube
```

内参顺序为 fx fy cx cy，示例值仅演示参数格式，使用时换成标定结果。深度必须为与彩色图对齐、同分辨率的单通道 uint16 PNG，单位毫米。取掩膜内部距边界最远的像素，以其周围内部区域的有效深度中位数为 Z，反投影得到 X、Y、Z。相机坐标向右、向下、向前为正。xyz_mm 对应这个内部采样点，可能与框中心不同。无深度时只返回二维结果。代码不连接底盘或机械臂，未进行手眼标定、运动控制或实车抓取测试。

## 方法和复核

1. vision.py 用四边形检测和透视校正把卡片对齐到 12 × 12 网格。四个方向的模板比对与卷积网络必须一致。模板由 ISCC 2026 复合智能体赛项规则解读第 4 页的两张任务卡按格二值化得到。
2. objects.py 在 HSV 空间找候选区域，做形态学处理，保留外轮廓。候选缩放时保持长宽比，亮度归一化只用于形状分类。颜色使用边缘向内收缩两像素后的原图 RGB 中位数。最强通道至少为 35，与次强通道差值至少为最强值的 23%，且至少 80% 的内部像素同意该通道，否则返回 unknown。
3. experiment.py 实现卷积、ReLU、全连接、Softmax 和反向传播。shapes.py 提供正交投影和 Adam 训练。train.py 用 5,400 个透视投影样本重新训练整图候选分类器，俯角 6° 至 87°，每类 1,800 张，18 轮。scene.npz 与裁剪图对照实验的 shapes.npz 分开使用。
4. benchmark.py 只把画面和请求颜色传给识别器。真实形状、位置只用于计分。IoU 至少 0.5 的框按重叠度从高到低一对一匹配。选取成功要求只读到一张正确卡片，返回的唯一目标形状和目标框均正确，指定颜色时还需颜色正确。未选择计入分母。

```sh
python experiment.py check
python shapes.py check
python example512.py
python benchmark.py
```

前两条生成报告中的卡片遮挡和三视角分类结果。最后一条在 results 下写入逐图 CSV、示例图和汇总。重新训练请依次执行 python experiment.py train、python shapes.py train、python train.py，会覆盖同名权重。不同数值库或硬件可能使训练结果略有波动。

## 整图结果

| 条件 | 正确选取 | 未选择 | 错选 | 形状正确 | 颜色正确 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 常规视角 | 300/300 | 0 | 0 | 900/900 | 900/900 |
| 大俯角或低俯角并增强模糊与噪声 | 292/300 | 8 | 0 | 894/900 | 900/900 |
| 同形异色与同色异形同时出现 | 300/300 | 0 | 0 | 900/900 | 900/900 |

每组使用编号 90000 至 90299，三组共享基础种子。测试编号与开发样例分开，训练和测试使用同一投影生成器及已知卡片图案。每帧物块分开放置，圆柱体直立。颜色请求由调用方提供，卡片只给形状。8 次未选择包括 4 次多候选、2 次缺少匹配、2 次分数过低。分数未经概率校准。

这些数字仅描述固定合成场景下的功能验证。真实光照、遮挡、横放圆柱、未知干扰物和相机标定均可能影响结果。没有赛时源码、权重和实车录像可供逐帧比对，不能据此推算赛时系统的复现比例或抓取成功率。
