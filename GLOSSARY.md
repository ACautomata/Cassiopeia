# Cassiopeia

Cassiopeia 矫正影印版教材的扫描页。输入是 PDF 中的栅格页图像。输出是矫正后的单页图像。

## Language

### 处理对象

**影印版 (Reprint Edition)**:
用照相制版方式重印的教材。它的扫描 PDF 是本项目的输入。
_Avoid_: 扫描件、复印本

**页 (Page)**:
PDF 中的一张栅格图像。矫正的基本单位。
_Avoid_: 图片、扫描件

**变形类型 (Deformation Class)**:
一页的变形所属的类别。四个：平面页、可展弯曲页、折痕页、不可判定页。矫正流程按它选择分支。
_Avoid_: 情况、case

**平面页 (Flat Page)**:
没有弯曲的页。变形只有透视。

**可展弯曲页 (Smoothly Curved Page)**:
平滑弯曲且没有折痕的页。它是可展曲面。

**折痕页 (Creased Page)**:
有一条或多条尖锐折线的页。折线两侧各是可展曲面。

**不可判定页 (Unclassified Page)**:
形状线索不足以判定变形类型的页。

**曲面模型 (Surface Model)**:
可展弯曲页展开时拟合的可展曲面。由简到繁三种：柱面、锥面、一般可展。

**折痕线 (Crease Line)**:
折痕页上的一条尖锐折线。在扫描里表现为穿过页面的亮脊或暗脊，两侧文本行向相反方向弯。

### 页的颜色类型

**黑白页 (Monochrome Page)**:
按页的饱和度判定为黑白的页。输出做分区域二值化。
_Avoid_: 灰度页、单色页

**彩色页 (Color Page)**:
按页的饱和度判定为彩色的页。输出做光度处理。

**分区域二值化 (Region-Segmented Binarization)**:
文字区域二值化，图像区域保留灰度。黑白页的输出方式。
_Avoid_: 整页二值化

### 矫正

**页面修复 (Page Restoration)**:
对一页做的几何矫正和光度处理的总称。
_Avoid_: 矫正 (当指整条流水线时)

**矫正 (Rectification)**:
把一页变形的图像还原为平面正视图的过程。由透视矫正和曲面展平组成。
_Avoid_: 校正、拉平、修复

**逐页自动矫正 (Automatic Per-Page Rectification)**:
无人工介入。对每一页自动判断变形类型，然后矫正。
_Avoid_: case by case 处理、手动矫正

**尽力而为 (Best-Effort)**:
每一页都输出矫正结果。不做回退。每页记录矫正质量。
_Avoid_: 回退链、跳过

**矫正质量 (Rectification Quality)**:
对矫正后的一页的自动评分。每一页一个。无人工介入。
_Avoid_: QC、分数

**透视矫正 (Planar Rectification)**:
对平面页做的矫正。几何上等价于一个单应变换。
_Avoid_: 投影、旋转、平移

**曲面展平 (Dewarping)**:
对弯曲页做的矫正。几何上是可展曲面的展开。
_Avoid_: 展平、去弯曲

**等距展开 (Isometric Unrolling)**:
曲面展平的输出保证。沿直纹线的弧长在展开前后相等。
_Avoid_: 拉直基线、行间插值

**光度处理 (Photometric Processing)**:
对页的像素值做的处理。不改变几何。
_Avoid_: 校正、增强

### 测试

**合成变形族 (Synthetic Deformation Family)**:
合成生成器产生的一类已知变形。六个：相似、单应、柱面、锥面、一般可展、折痕。带真值。

### 几何约束

**可展曲面约束 (Developable-Surface Constraint)**:
纸不可拉伸。变形后的页高斯曲率处处为 0。这是一个约束，不是一个方法。
_Avoid_: 拓扑学性质、高斯定理

**直纹线 (Ruling)**:
可展曲面上的一族直线。在图像里对应保持笔直的竖笔画。展开时沿直纹线保持弧长。
_Avoid_: 母线、条纹

**等距不变性 (Isometric Invariance)**:
高斯曲率在等距变换下不变的性质。即高斯的绝妙定理。
_Avoid_: 高斯定理

### 形状恢复

**形状线索 (Shape Cue)**:
从图像推断页面三维形状所用的图像特征。按优先级使用。文本行优先。
_Avoid_: 特征 (当指形状线索时)

**单应变换 (Homography)**:
平面到平面的透视投影变换。包含相似变换。
_Avoid_: 投影

**相似变换 (Similarity Transform)**:
旋转、平移和均匀缩放的组合。
_Avoid_: 旋转、平移
