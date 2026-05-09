import json
import xml.etree.ElementTree as ET
from shapely.geometry import Point, Polygon, MultiPolygon
from shapely.ops import unary_union

KML_PATH = "dataset/zhejiang.kml"   # 你的浙江省kml
POINT_JSON = "dataset/lon_lats.json"                            # 你的采样点
OUT_JSON = "dataset/lon_lats_zhejiang.json"                     # 输出

def parse_kml_polygons(kml_path):
    # 你的这个 KML 是 gb2312 编码
    with open(kml_path, "rb") as f:
        text = f.read().decode("gb2312", errors="ignore")

    root = ET.fromstring(text)
    ns = {"kml": "http://www.opengis.net/kml/2.2"}

    polygons = []

    for placemark in root.findall(".//kml:Placemark", ns):
        for poly in placemark.findall(".//kml:Polygon", ns):
            coord_text = poly.findtext(
                ".//kml:outerBoundaryIs/kml:LinearRing/kml:coordinates",
                namespaces=ns
            )
            if not coord_text:
                continue

            coords = []
            for item in coord_text.strip().split():
                parts = item.split(",")
                if len(parts) < 2:
                    continue
                lon = float(parts[0])
                lat = float(parts[1])
                coords.append((lon, lat))

            if len(coords) >= 3:
                polygons.append(Polygon(coords))

    return polygons

# 1) 读取浙江省 KML 多边形
polygons = parse_kml_polygons(KML_PATH)
print(f"读取到 polygon 数量: {len(polygons)}")

# 2) 合并成一个几何对象
zhejiang_geom = unary_union(polygons)

# 3) 读取采样点
with open(POINT_JSON, "r", encoding="utf-8") as f:
    lon_lats = json.load(f)

# 4) 筛选
result = []
result_with_idx = []

for idx, item in enumerate(lon_lats):
    lon, lat = item[0], item[1]
    pt = Point(lon, lat)

    # covers 比 contains 更稳，边界上的点也算进去
    if zhejiang_geom.covers(pt):
        result.append([lon, lat])
        result_with_idx.append({
            "idx": idx,
            "lon": lon,
            "lat": lat
        })

# 5) 保存
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)

with open("lon_lats_zhejiang_with_idx.json", "w", encoding="utf-8") as f:
    json.dump(result_with_idx, f, ensure_ascii=False, indent=2)

print(f"原始点数: {len(lon_lats)}")
print(f"浙江省内点数: {len(result)}")
print(f"已保存到: {OUT_JSON}")