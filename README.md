智慧航拍-无人机高清航拍农村建筑损伤检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f30bd355010946ec88e40a67c1dc42cf.png)


1307张，提供yolo，voc，coco三种标注方式
图像尺寸:3648*5472
类别数量:5类
训练集图像数量:915; 验证集图像数量:260； 测试集图像数量:132
类别名称: 每一类图像数 ，每一类标注数
dampness 返潮 611 1984
structure_damage 结构损坏 761 1758
plaster damage 抹灰层损坏 818 2490
vegetation 滋生植被 390 1020
wall_crack 墙体裂缝 655 1801
image num: 1307
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/18b3ccbe52d44dc8a5ee042f2ee144a7.png)


# 无人机高清航拍农村建筑损伤检测数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a8abe0af9a554a06bd9d436f2e826b11.png)

## 数据集信息表
|项目|参数详情|
| ---- | ---- |
|数据集名称|无人机高清航拍农村建筑损伤检测数据集|
|图像总数量|1307张|
|图像分辨率|3648×5472|
|标注格式|YOLO、VOC、COCO三种标注格式|
|类别数量|5类|
|数据集划分|训练集：915张；验证集：260张；测试集：132张|
|类别统计|dampness(返潮)：图像数611，标注数1984<br>structure_damage(结构损坏)：图像数761，标注数1758<br>plaster damage(抹灰层损坏)：图像数818，标注数2490<br>vegetation(滋生植被)：图像数390，标注数1020<br>wall_crack(墙体裂缝)：图像数655，标注数1801|
|应用场景|农村房屋安全排查、危房筛查、乡村建筑病害巡检、无人机农房损伤检测、乡村房屋风险评估|

## labels.txt
```
dampness
structure_damage
plaster damage
vegetation
wall_crack
```

## 数据集关键词
`无人机航拍`、`农村建筑损伤检测`、`危房检测`、`墙体裂缝`、`建筑返潮`、`乡村房屋巡检`、`YOLO数据集`、`建筑病害识别`、`农房安全评估`、`高空建筑缺陷检测`

## yolo配置文件 `rural_building_damage.yaml`
```yaml
path: ./rural_building_damage_dataset
train: images/train
val: images/val
test: images/test

names:
  0: dampness
  1: structure_damage
  2: plaster damage
  3: vegetation
  4: wall_crack
```

## YOLOv11简易训练代码
```python
from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11n.pt")
    results = model.train(
        data="rural_building_damage.yaml",
        epochs=50,
        imgsz=1024,
        batch=4,
        device="cpu",
        workers=2,
        project="rural_building_exp",
        name="uav_rural_house_damage"
    )
```

## 推理代码
```python
from ultralytics import YOLO

model = YOLO("./rural_building_exp/uav_rural_house_damage/weights/best.pt")
res = model.predict("test.jpg", conf=0.25, save=True)
```

## 依赖
```bash
pip install ultralytics opencv-python torch
```

## 数据集备选名称
### 中文
1. 无人机航拍乡村房屋病害检测数据集
2. 高空航拍农村住宅建筑损伤YOLO数据集
3. 乡村危房多缺陷目标检测数据集
4. UAV农村房屋墙体裂缝返潮病害检测数据集



