import json
from shapely.geometry import Point, shape
from shapely.ops import unary_union

USA_GEOJSON = "dataset/usa.geojson"          # 美国边界 geojson
POINT_JSON = "dataset/lon_lats.json"         # 采样点
OUT_JSON = "dataset/lon_lats_usa.json"       # 输出

def load_usa_geom(geojson_path):
    with open(geojson_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    geoms = []

    # FeatureCollection
    if data["type"] == "FeatureCollection":
        for feat in data["features"]:
            props = feat.get("properties", {})
            geom = feat.get("geometry")
            if geom is None:
                continue

            # 如果 geojson 里不止美国，可以按名称筛一下
            name = (
                props.get("name")
                or props.get("NAME")
                or props.get("admin")
                or props.get("ADMIN")
                or props.get("country")
                or props.get("COUNTRY")
            )

            # 如果文件本身就只有美国边界，可以把下面这个 if 去掉
            if name in ["United States of America", "United States", "USA", "US", None]:
                geoms.append(shape(geom))

    # 单个 Geometry / Feature
    elif data["type"] == "Feature":
        geoms.append(shape(data["geometry"]))
    else:
        geoms.append(shape(data))

    if not geoms:
        raise ValueError("没有从 geojson 中读取到美国边界几何")

    return unary_union(geoms)

# 1) 读取美国边界
usa_geom = load_usa_geom(USA_GEOJSON)
print("美国边界加载完成")

# 2) 读取采样点
with open(POINT_JSON, "r", encoding="utf-8") as f:
    lon_lats = json.load(f)

# 3) 筛选
result = []
result_with_idx = []

for idx, item in enumerate(lon_lats):
    lon, lat = item[0], item[1]
    pt = Point(lon, lat)

    # covers 比 contains 更稳，边界点也算进去
    if usa_geom.covers(pt):
        result.append([lon, lat])
        result_with_idx.append({
            "idx": idx,
            "lon": lon,
            "lat": lat
        })

# 4) 保存
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

with open("dataset/lon_lats_usa_with_idx.json", "w", encoding="utf-8") as f:
    json.dump(result_with_idx, f, ensure_ascii=False, indent=2)

print(f"原始点数: {len(lon_lats)}")
print(f"美国区域内点数: {len(result)}")
print(f"已保存到: {OUT_JSON}")