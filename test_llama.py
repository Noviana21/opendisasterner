
import os
import ctypes
from pathlib import Path

# Lokasi library
project_dir = Path(__file__).parent
site_packages = project_dir / ".venv" / "Lib" / "site-packages"

lib_dir = site_packages / "llama_cpp" / "lib"
torch_lib = site_packages / "torch" / "lib"

# Pertahankan direktori DLL
dll_dirs = [
    os.add_dll_directory(str(lib_dir.resolve())),
    os.add_dll_directory(str(torch_lib.resolve())),
]

# Muat dependensi secara berurutan
dll_names = [
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml.dll",
    "ggml-cuda.dll",
]

loaded_dlls = []

for name in dll_names:
    dll_path = lib_dir / name
    loaded_dlls.append(ctypes.WinDLL(str(dll_path)))
    print(f"Berhasil memuat: {name}")

# Sekarang impor llama_cpp
from llama_cpp import llama_supports_gpu_offload

print("\nImport llama_cpp berhasil!")
print("GPU offload tersedia:", llama_supports_gpu_offload())
