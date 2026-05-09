
import json, os, glob, re
from collections import defaultdict

base = 'dataset_zhenhai/windows/res_10'

total_windows = 0
non_empty_windows = 0
missing_month_windows = []
complete_windows = []
zero_windows = []

# 文件检查统计
layer_file_stats = defaultdict(lambda: {'has_item': 0, 'completed': 0, 'has_tif': 0, 'missing_completed': [], 'missing_tif': []})

for f in sorted(glob.glob(f'{base}/*/items.json')):
    data = json.load(open(f))
    window = os.path.dirname(f)
    window_name = os.path.basename(window)
    total_windows += 1

    present_months = set()
    all_months = set()
    for layer in data:
        m = re.search(r'mo(\d+)$', layer['layer_name'])
        if not m:
            continue
        layer_name = layer['layer_name']
        month = int(m.group(1))
        all_months.add(month)

        if not layer['serialized_item_groups']:
            continue
        present_months.add(month)

        # 检查该 layer 下的文件是否实际存在
        layer_dir = os.path.join(window, 'layers', layer_name)
        layer_file_stats[layer_name]['has_item'] += 1

        # 检查 completed 标记
        completed_path = os.path.join(layer_dir, 'completed')
        if os.path.exists(completed_path):
            layer_file_stats[layer_name]['completed'] += 1
        else:
            layer_file_stats[layer_name]['missing_completed'].append(window_name)

        # 检查 geotiff.tif（在任意子目录下）
        tif_files = glob.glob(os.path.join(layer_dir, '**', 'geotiff.tif'), recursive=True)
        if tif_files:
            layer_file_stats[layer_name]['has_tif'] += 1
        else:
            layer_file_stats[layer_name]['missing_tif'].append(window_name)

    if present_months:
        non_empty_windows += 1
        missing = sorted(all_months - present_months)
        if missing:
            missing_str = ', '.join(f'mo{mo:02d}' for mo in missing)
            missing_month_windows.append((window, missing_str))
        else:
            complete_windows.append(window)
    else:
        zero_windows.append(window)

print('=== 统计汇总 ===')
print(f'总窗口数:             {total_windows}')
print(f'有数据的窗口数:       {non_empty_windows}')
print(f'  其中月份完整:       {len(complete_windows)}')
print(f'  其中存在缺失月份:   {len(missing_month_windows)}')

print()
print('=== 各 layer 文件完整性检查 ===')
print(f'{"layer":<25} {"有item":>6} {"completed":>10} {"有tif":>6} {"缺completed":>12} {"缺tif":>8}')
print('-' * 75)
for layer_name in sorted(layer_file_stats.keys()):
    s = layer_file_stats[layer_name]
    print(f'{layer_name:<25} {s["has_item"]:>6} {s["completed"]:>10} {s["has_tif"]:>6} '
          f'{len(s["missing_completed"]):>12} {len(s["missing_tif"]):>8}')

# 详细列出有问题的窗口
for layer_name in sorted(layer_file_stats.keys()):
    s = layer_file_stats[layer_name]
    if s['missing_completed']:
        print(f'\n[{layer_name}] 缺少 completed 的窗口:')
        for w in s['missing_completed'][:10]:
            print(f'  {w}')
        if len(s['missing_completed']) > 10:
            print(f'  ... 共 {len(s["missing_completed"])} 个')
    if s['missing_tif']:
        print(f'\n[{layer_name}] 缺少 geotiff.tif 的窗口:')
        for w in s['missing_tif'][:10]:
            print(f'  {w}')
        if len(s['missing_tif']) > 10:
            print(f'  ... 共 {len(s["missing_tif"])} 个')

print()
print('=== 没有数据的窗口 ===')
for w in zero_windows:
    print(f'  {w}')

print()
print('=== 有数据且月份完整的窗口 ===')
for w in complete_windows:
    print(f'  {w}')

print()
print('=== 有数据但存在缺失月份的窗口 ===')
for w, missing_str in missing_month_windows:
    print(f'  {w}  缺失: {missing_str}')
