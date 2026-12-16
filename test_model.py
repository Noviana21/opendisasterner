
import os
import ctypes
from pathlib import Path

project_dir = Path(__file__).parent
site_packages = project_dir / ".venv" / "Lib" / "site-packages"

lib_dir = site_packages / "llama_cpp" / "lib"
torch_lib = site_packages / "torch" / "lib"

# DLL directories
dll_dirs = [
    os.add_dll_directory(str(lib_dir.resolve())),
    os.add_dll_directory(str(torch_lib.resolve())),
]

# Load dependencies in order
loaded_dlls = []

for name in [
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml.dll",
    "ggml-cuda.dll",
]:
    loaded_dlls.append(ctypes.WinDLL(str(lib_dir / name)))

from llama_cpp import Llama

model_path = Path(
    r"D:\HuggingFace\GGUF\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
)

print("Memuat model LLaMA 3.1 8B...")

llm = Llama(
    model_path=str(model_path),
    n_ctx=2048,
    n_gpu_layers=0,
    n_batch=128,
    verbose=True
)

print("\nModel berhasil dimuat!")

response = llm.create_chat_completion(
    messages=[
        {
            "role": "user",
            "content": "Explain briefly what a disaster is."
        }
    ],
    max_tokens=100
)

print("\nJawaban model:")
print(response["choices"][0]["message"]["content"])
