# Copernicus 预训练数据制备手册

---

## 目录

1. [整体流程概览](#1-整体流程概览)
2. [核心概念](#2-核心概念)
3. [模态说明](#3-模态说明)
4. [环境准备](#4-环境准备)
5. [逐步执行](#5-逐步执行)



---

## 1. 整体流程概览

```
原始数据（.tif/.tiff/.nc）
       │
       ▼
【阶段一：数据准备与切片】
  Step 1  create_windows    — 按照ERA5建立空间窗口，基于高斯采样生成S1/S2/自有SAR/自有可见光局部采样点
  Step 2  copernicus_prepare —  转换S1/S2/自有SAR/自有可见光/S3/S5/DEM数据为.tif数据，转投影并进行切片
       │
       ▼
【阶段二：空间索引与质量过滤】
  Step 3  generate_global_index   — 递归扫描数据目录并生成全局索引
  Step 4  filter    — 过滤高质量子集，移除损坏文件
       │
       ▼
【阶段三：打包为WebDataset训练格式】
  Step 5  offline_preprocessing — 离线预处理与张化
  Step 6  convert_to_webdataset — 写入WebDataset分片
       │
       ▼
训练文件（.tar）
```
---

## 2. 核心概念

### 2.1 空间窗口

Copernicus 的空间窗口采用 ERA5 网格单元定义，每个 ERA5 网格单元的大小为 **0\.25° × 0\.25°**，对应的地表面积约为**28 km × 28 km**（约 784 km²）。这是所有模态数据的统一空间参考范围。

### 2.2 空间分辨率（GSD）

**GSD（Ground Sampling Distance，地面采样距离）** 是遥感影像中一个像素对应的地面实际大小。例如 GSD 为 10 m/像素，表示图像上 1 个像素代表地面 10 m × 10 m 的区域。GSD 数值越小，空间分辨率越高，细节越精细。

### 2.3 时间采样方式

|模态|时间采样策略|时间点数|说明|
|---|---|---|---|
|S1 / S2|四季采样|4|每个局部 patch 下载春、夏、秋、冬各一张|
|S3|年内多次采样|8|全年均匀选取 8 个时间点（经云过滤后可能不足）|
|S5P（CO, NO₂, O₃, SO₂）|月均值|12|全年 12 个月的月均值|
|DEM|静态|1|无时间维度|

## 3. 模态说明

### 3.1 模态信息汇总

|来源|传感器|模态|原始数据分辨率|图像尺寸（像素）|对应地面范围|原始数据格式|
|---|---|---|---|---|---|---|
|S1|Sentinel\-1 GRD|SAR，2维（实部/虚部）|**10 m**|264 × 264|2\.64 km × 2\.64 km（局部 patch）|图像（.tif）|
|S2|Sentinel\-2 TOA|高光谱，13维|**10 m-60 m**（见下）|264 × 264|2\.64 km × 2\.64 km（局部 patch）|图像（.jp2）|
|S3|Sentinel\-3 OLCI|高光谱，21维|**300 m**|96 × 96|28\.8 km × 28\.8 km（整网格）|NetCDF|
|S5P|Sentinel\-5P|大气柱数据|**1 km**|28 × 28|28 km × 28 km（整网格）|NetCDF|
|DEM|自有DEM|DEM|**30 m**|960 × 960|28\.8 km × 28\.8 km（整网格）|图像（.tif）|
|国产光学数据|-|可见全色，1维或可见多光谱，4维|-|-|图像（.tif）|
|国产高光谱数据|-|高光谱，？维|-|-|图像（.tif）|
|国产SAR数据|-|SAR，2维（实部/虚部）|-|-|图像（.tif）|

### 3.2 S1、S2数据采样策略

由于 S1/S2 分辨率高（10 m），覆盖整个 28 km × 28 km 网格会导致数据量过大（约 2800×2800 像素）。因此原论文采用 **高斯采样策略**，在网格中采样一个至多个264 × 264像素区域进行下载。该采样流程基于全球城市分布进行随机采样，具体过程为：

|步骤|说明|
|---|---|
|1\. 确定采样中心|全球 Top\-10K 人口最多的城市|
|2\. 高斯采样|在每个城市周围 50 km 范围内，按高斯分布随机采样位置|
|3\. 采样数量|共采样约 **100 万个** 局部位置|
|4\. 极地补充|额外采样约 4 万个极地区域位置（均匀采样）|
|5\. 网格归属|每个采样位置按其经纬度归入对应的 0\.25° 网格|
|6\. 空网格填充|未被覆盖的网格，在中心附近均匀采样 1\-2 个补丁|

本次实验的采样策略待定，与下载策略紧密相关。

### 3.3 S2 高光谱数据

Sentinel-2 TOA (MSI) 波段信息

| 波段 | 中心波长 (nm) | 带宽 (nm) | 分辨率 | 描述 |
|------|--------------|-----------|--------|------|
| B1   | 443          | 20        | 60 m   | 气溶胶检测 |
| B2   | 490          | 65        | 10 m   | 蓝光 |
| B3   | 560          | 35        | 10 m   | 绿光 |
| B4   | 665          | 30        | 10 m   | 红光 |
| B5   | 705          | 15        | 20 m   | 红边1（植被） |
| B6   | 740          | 15        | 20 m   | 红边2 |
| B7   | 783          | 20        | 20 m   | 红边3 |
| B8   | 842          | 115       | 10 m   | 近红外（NIR） |
| B8A  | 865          | 20        | 20 m   | 窄近红外 |
| B9   | 945          | 20        | 60 m   | 水汽 |
| B10  | 1375         | 30        | 60 m   | 卷云检测 |
| B11  | 1610         | 90        | 20 m   | 短波红外1（SWIR） |
| B12  | 2190         | 180       | 20 m   | 短波红外2 |

S2原始数据中，不同波段分辨率不同，需统一采样到同一分辨率（10m/2m）处理。该部分数据采样时采用**双线性插值**（暂定）。其中，部分数据缺失部分谱段，例如仅包含B2、B3、B4、B8，此时相当于4维多光谱数据。具体保留策略需经下载统计后确定。

### 3.4 S3、S5P NetCDF数据

S3、S5P原始NetCDF数据，为采用二维经纬度表示的遥感 swath 数据，无法直接转换为标准栅格格式或用于后续处理流程。针对二维网格的每个点，这些数据将经纬度以 lat(y, x) 和 lon(y, x) 的形式存储，属于非规则网格结构，缺乏统一的空间分辨率和仿射变换（affine transform）或明确的坐标参考系统（CRS）。因此，这些数据在使用前需先进行重投影或插值重采样，将其转换为规则格点数据（GeoTIFF），以确保空间一致性和后续处理的正确性。

该部分数据采样时采用**双线性插值**（暂定）。

### 3.5 Sentinel-3 OLCI 波段信息

| 波段 | 中心波长 (nm) | 带宽 (nm) |  描述 |
|------|--------------|-----------|------|
| Oa01 | 400          | 15        | 气溶胶/海洋颜色 |
| Oa02 | 412.5        | 10        | 蓝光 |
| Oa03 | 442.5        | 10        | 蓝光（叶绿素吸收） |
| Oa04 | 490          | 10        | 蓝绿 |
| Oa05 | 510          | 10        | 绿光 |
| Oa06 | 560          | 10        | 叶绿素参考 |
| Oa07 | 620          | 10        | 红光 |
| Oa08 | 665          | 10        | 叶绿素吸收 |
| Oa09 | 673.75       | 7.5       | 叶绿素荧光 |
| Oa10 | 681.25       | 7.5       | 荧光峰 |
| Oa11 | 708.75       | 10        | 红边 |
| Oa12 | 753.75       | 7.5       | 红边/植被 |
| Oa13 | 761.25       | 2.5       | 氧气吸收 |
| Oa14 | 764.375      | 3.75      | 氧气吸收 |
| Oa15 | 767.5        | 2.5       | 氧气吸收 |
| Oa16 | 778.75       | 15        | 大气校正 |
| Oa17 | 865          | 20        | 近红外 |
| Oa18 | 885          | 10        | 水体/云 |
| Oa19 | 900          | 10        | 水汽 |
| Oa20 | 940          | 20        | 水汽吸收 |
| Oa21 | 1020         | 40        | 大气校正/气溶胶 |

Sentinel-3数据GSD统一为300m，需经前述过程转换为规则格点数据。
---

## 4. 环境准备

```bash
pip install -r requirements.txt
```

---

## 5. 逐步执行

### Step 1  按照ERA5建立空间窗口
运行\Copernicus-FM-main\Copernicus-Pretrain\data_collection\utils中的 sample_era5_grids_land.ipynb，生成两个关键文件：
grid_index_land_s3.csv：包含所有需要处理的 0.25° 网格，列：grid_id, lon, lat
sampled_locations_s2.csv：包含 S1/S2 局部采样点，列：grid_id, local_patch_id, lon, lat

### Step 2  数据处理与切片
分别处理S1/S2/自有SAR/自有可见光/S3/S5P/DEM，统一投影（S1/S2/自有SAR/自有可见光用UTM，其余用WGS84），并裁剪到固定尺寸，输出目录结构如下：

```bash
Copernicus-Pretrain # geotiff
├── Sentinel-1
│   ├── images
│   │   ├── gridId_lon_lat
│   │   │   ├── localId_lon_lat
│   │   │   │   ├── s1_fname_1.tif
│   │   │   │   ├── s1_fname_2.tif
│   │   │   │   ├── ...
│   │   │   │   ├── s1_fname_4.tif
│   │   │   ├── ...
│   |   ├── ...
├── Sentinel-2
|   ├── ... # mostly paired with S1
├── 自有SAR
|   ├── ... # mostly paired with S1
├── 自有可见光
|   ├── ... # mostly paired with S1
├── Sentinel-3
|   ├── images
│   │   ├── gridId_lon_lat
│   │   │   ├── s3_fname_1.tif
│   │   │   ├── ...
│   │   │   ├── s3_fname_8.tif
│   |   ├── ...
├── Sentinel-5P
|   ├── images
│   │   ├── CO_column_number_density
│   │   │   ├── gridId_lon_lat
│   │   │   │   ├── s5p_co_fname_1.tif
│   │   │   │   ├── ...
|   │   |   |   ├── s5p_co_fname_12.tif
│   │   │   ├── ...
│   │   ├── NO2_column_number_density
|   │   |   ├── ... # similar to CO
│   │   ├── O3_column_number_density
│   │   |   ├── ... # similar to CO
│   │   ├── SO2_column_number_density
│   │   |   ├── ... # similar to CO
├── DEM
|   ├── images
│   │   ├── gridId_lon_lat
│   │   │   ├── dem.tif
│   │   ├── ...
├── fnames_all_1m.json.gz # filenames for all 1M ERA5 grids (most is empty)
├── fnames_union_310k.json.gz # filenames for 310K grids with at least one modality
├── fnames_joint_220k.json.gz # filenames for 220K grids with all modalities
```

### Step 3  生成索引

运行\Copernicus-FM-main\Copernicus-Pretrain\data_collection\utils中的count_all_fnames.py

```bash
python utils/count_all_fnames.py --root-dir /path/to/output --out fnames_all.json.gz
```

fnames_all.json.gz：所有网格的索引（含缺失模态）

### Step 4 质量过滤

移除损坏文件，筛选模态齐全的网格

```bash
python utils/count_all_fnames_filter.py --input fnames_all.json.gz --output-aligned fnames_joint_220k.json.gz
```
fnames_joint_220k.json.gz：仅包含模态齐全的网格

### Step 5 离线预处理与张化

读取索引文件，对每个网格：
S1/S2/自有SAR/自有可见光：多个局部patch和季节堆叠为[num_patches, 4, C, H, W]，不足4季则随机重复填充
S3：8个时间戳，不足则填充。
S5P：4个变量各12个月均值，不足则填充。
DEM：元数据整理为JSON字典。

### Step 6 打包成WebDataset训练文件

```python
from data_loading.copernicuspretrain_dataset_webdataset import CopernicusPretrain

shards_path = 'data/example_100_webdataset/example-{000000..000009}.tar'
data_size = 100
batch_size = 1

copernicus_pretrain = CopernicusPretrain(shards_path, batch_size=batch_size, num_workers=2, shuffle=10, shardshuffle=True, resampled=True)
dataloader = copernicus_pretrain.get_dataloader()

# Since we are using resampling, the dataset is infinite; set an artificial epoch size.
dataloader = dataloader.with_epoch(data_size // batch_size)
dataloader = dataloader.with_length(data_size // batch_size)


for sample in dataloader:
    sample_s1, sample_s2, sample_s3, sample_co, sample_no2, sample_o3, sample_so2, sample_dem, meta = sample
    print(meta)
    break
```

