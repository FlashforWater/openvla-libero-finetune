import os
import h5py

DEFAULT_HDF5 = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--yifengzhu-hf--LIBERO-datasets/snapshots/"
    "f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial/"
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate_demo.hdf5"
)
filepath = os.environ.get("LIBERO_HDF5", DEFAULT_HDF5)

def print_structure(name, obj):
    if isinstance(obj, h5py.Dataset):
        print(f"  {name}: shape={obj.shape}, dtype={obj.dtype}")

with h5py.File(filepath, 'r') as f:
    print("顶层 keys:", list(f.keys()))
    print("\ndata keys:", list(f['data'].keys()))
    print("\n第一个 demo 的结构:")
    demo = f['data/demo_0']
    print("demo_0 keys:", list(demo.keys()))
    print("\nobs keys:", list(demo['obs'].keys()))
    print("\n所有数据集:")
    demo.visititems(print_structure)
