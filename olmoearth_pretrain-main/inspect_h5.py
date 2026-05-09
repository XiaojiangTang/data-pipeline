import sys
import h5py
import numpy as np


def format_attrs(obj):
    if len(obj.attrs) == 0:
        return "None"
    lines = []
    for k, v in obj.attrs.items():
        if isinstance(v, np.ndarray):
            v_show = f"ndarray shape={v.shape} dtype={v.dtype} value={v}"
        else:
            v_show = repr(v)
        lines.append(f"    - {k}: {v_show}")
    return "\n".join(lines)


def inspect_item(name, obj):
    indent = "  " * name.count("/")
    if isinstance(obj, h5py.Dataset):
        print(f"{indent}[Dataset] {name}")
        print(f"{indent}  shape: {obj.shape}")
        print(f"{indent}  dtype: {obj.dtype}")
        print(f"{indent}  compression: {obj.compression}")
        print(f"{indent}  compression_opts: {obj.compression_opts}")
        print(f"{indent}  shuffle: {obj.shuffle}")
        print(f"{indent}  chunks: {obj.chunks}")

        # 尝试打印数值范围/示例
        try:
            if obj.size > 0 and np.issubdtype(obj.dtype, np.number):
                arr = obj[...]
                print(f"{indent}  min: {np.min(arr)}")
                print(f"{indent}  max: {np.max(arr)}")
                print(f"{indent}  mean: {np.mean(arr)}")
            elif obj.size > 0:
                sample = obj[...]
                print(f"{indent}  sample: {sample}")
        except Exception as e:
            print(f"{indent}  stats read failed: {e}")

        print(f"{indent}  attrs:")
        print(format_attrs(obj))

    elif isinstance(obj, h5py.Group):
        print(f"{indent}[Group]   {name}")
        print(f"{indent}  attrs:")
        print(format_attrs(obj))


def inspect_h5(h5_path):
    with h5py.File(h5_path, "r") as f:
        print(f"=== Inspect H5: {h5_path} ===")
        print("\n[Root attrs]")
        print(format_attrs(f))
        print("\n[Structure]")
        f.visititems(inspect_item)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_h5.py your_file.h5")
        sys.exit(1)

    h5_path = sys.argv[1]
    inspect_h5(h5_path)