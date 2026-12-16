import os
import ctypes
import pandas as pd
from pathlib import Path
import json
import ast


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(
    r"D:\HuggingFace\GGUF\Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
)

# --------------------------------REFINE
def get_entity_examples(entity_types, max_examples=5):
    train_path = (
        PROJECT_DIR / "data" / "HUMAID-NER" / "train.parquet"
    )

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training data tidak ditemukan: {train_path}"
        )

    df = pd.read_parquet(train_path)

    examples = {
        entity_type: []
        for entity_type in entity_types
    }

    for _, row in df.iterrows():
        text = row["text"]
        entities = row["entities"]

        for entity in entities:
            entity_type = entity["entity_type"]

            if entity_type not in examples:
                continue

            if len(examples[entity_type]) >= max_examples:
                continue

            start = entity["start_char"]
            end = entity["end_char"]

            marked_text = (
                text[:start]
                + "###"
                + text[start:end]
                + "###"
                + text[end:]
            )

            examples[entity_type].append(marked_text)

        if all(
            len(examples[entity_type]) >= max_examples
            for entity_type in entity_types
        ):
            break

    return examples


def save_entity_examples(examples):
    output_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "refine_examples.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            examples,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nContoh entity disimpan di: {output_path}")
# ---------------------------------------------------------------
def create_refine_prompt(entity_type, broadscan_description, sentences):

    sentences_text = "\n\n".join(
        f"**{sentence}**"
        for sentence in sentences
    )

    prompt = f"""
You are provided with a class.

Your task is to generate a brief and accurate description
that can generally represent that class in a sentence.

To better understand possible domains of the class,
you are provided with a list of sentences containing
entities related to the class, each entity is enclosed
within ### markers.

Include examples.

The description should be between 40 and 120 words.

Class: **{entity_type}**

BroadScan descriptions:
{broadscan_description}

Sentences:
{sentences_text}

Please generate the description of the class,
prefixed by exactly '###description:'
"""

    return prompt
# ---------------------------------------------------------------
def run_refine(llm, entity_type, broadscan_description, sentences):

    prompt = create_refine_prompt(
        entity_type,
        broadscan_description,
        sentences
    )

    print(f"\nMenjalankan Refine untuk {entity_type}...")

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=1000,
        temperature=0.1,
    )

    result = response["choices"][0]["message"]["content"]

    print(f"\nHasil Refine {entity_type}:")
    print(result)

    return result
# ---------------------------------------------------------------
def run_all_refine(llm, entity_types, broadscan_descriptions, examples):

    refined_descriptions = {}

    for entity_type in entity_types:

        broadscan_context = json.dumps(
            broadscan_descriptions[entity_type],
            indent=4,
            ensure_ascii=False
        )

        description = run_refine(
            llm,
            entity_type,
            broadscan_context,
            examples[entity_type]
        )

        refined_descriptions[entity_type] = description

    output_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "refined_descriptions.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            refined_descriptions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nSeluruh hasil Refine disimpan di: {output_path}")

    return refined_descriptions
# --------------------------------------------------------------
def save_final_descriptions():

    input_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "refined_descriptions.json"
    )

    output_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "descriptions.json"
    )

    with open(input_path, "r", encoding="utf-8") as file:
        refined_descriptions = json.load(file)

    final_descriptions = {}

    for entity_type, description in refined_descriptions.items():

        # Remove the Refine prefix
        clean_description = description.replace(
            "###description:", ""
        ).strip()

        final_descriptions[entity_type] = clean_description

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            final_descriptions,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nFinal descriptions berhasil disimpan!")
    print(f"Lokasi: {output_path}")

    return final_descriptions


# ============================================================
# 2. LOAD DLL DEPENDENCIES
# ============================================================

SITE_PACKAGES = PROJECT_DIR / ".venv" / "Lib" / "site-packages"

LLAMA_LIB_DIR = SITE_PACKAGES / "llama_cpp" / "lib"
TORCH_LIB_DIR = SITE_PACKAGES / "torch" / "lib"

# Keep DLL directories available while llama_cpp is running.
DLL_DIRECTORIES = [
    os.add_dll_directory(str(LLAMA_LIB_DIR.resolve())),
    os.add_dll_directory(str(TORCH_LIB_DIR.resolve())),
]

# Preload dependencies to avoid Windows DLL loading errors.
LOADED_DLLS = []

for dll_name in [
    "ggml-base.dll",
    "ggml-cpu.dll",
    "ggml.dll",
    "ggml-cuda.dll",
]:
    dll_path = LLAMA_LIB_DIR / dll_name
    LOADED_DLLS.append(ctypes.WinDLL(str(dll_path)))


# ============================================================
# 3. LOAD LLAMA MODEL
# ============================================================

from llama_cpp import Llama


def load_llama_model():
    """
    Load the local LLaMA 3.1 8B Instruct model.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    print("Memuat LLaMA 3.1 8B Instruct...")

    llm = Llama(
        model_path=str(MODEL_PATH),
        n_ctx=2048,
        n_gpu_layers=0,
        n_batch=128,
        verbose=False,
    )

    print("Model berhasil dimuat!")

    return llm

# --------------BROADSCAN
def create_broadscan_prompt(entity_types):
    types_text = ", ".join(entity_types)

    prompt = f"""
Provide a description for the following entity types: {types_text}.

Consider scenarios where an entity type may have different meanings
and provide context-aware descriptions accordingly.

Always return only a python dictionary 'descriptions'
between triple backticks containing the descriptions
for each entity type.

The expected output is the following:

```python
descriptions = {{
    "type 1": {{
        "general": "general description of type 1",
        "domain 1": "In domain 1, ... description of type 1 in domain 1",
        ...
    }},
    "type 2": {{
        "general": "general description of type 2",
        "domain 2": "In domain 2, ... description of type 2 in domain 2",
        ...
    }}
}}
```
"""
    return prompt
# -------running
def run_broadscan(llm, entity_types):
    prompt = create_broadscan_prompt(entity_types)

    print("\nMenjalankan BroadScan...")

    response = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_tokens=3000,
        temperature=0.1,
    )

    result = response["choices"][0]["message"]["content"]

    print("\nHasil BroadScan:")
    print(result)

    return result
# ----------save
def save_broadscan_result(result):
    output_dir = PROJECT_DIR / "data" / "HUMAID-NER"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "broadscan_descriptions.txt"

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(result)

    print(f"\nHasil BroadScan disimpan di: {output_path}")
# -------------------------------------------------------------
def load_broadscan_descriptions():

    broadscan_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "broadscan_descriptions.txt"
    )

    with open(broadscan_path, "r", encoding="utf-8") as file:
        content = file.read()

    # Find the Python dictionary in the BroadScan output
    start = content.find("descriptions = {")

    if start == -1:
        raise ValueError("Dictionary BroadScan tidak ditemukan.")

    start = content.find("{", start)
    end = content.rfind("}")

    descriptions_text = content[start:end + 1]

    descriptions = ast.literal_eval(descriptions_text)

    return descriptions


# ============================================================
# 4. TEST MODEL
# ============================================================

if __name__ == "__main__":

    # 1. Define HUMAID-NER entity types
    entity_types = [
        "LOCATION",
        "DISASTER_TYPE",
        "CASUALTY",
        "DISPLACED",
        "REQUEST",
        "RESOURCE",
        "RESCUE",
        "ORGANIZATION",
        "PERSON",
        "NUMBER",
    ]

    # 2. Load examples from JSON
    examples_path = (
        PROJECT_DIR
        / "data"
        / "HUMAID-NER"
        / "refine_examples.json"
    )

    with open(examples_path, "r", encoding="utf-8") as file:
        examples = json.load(file)

    # 3. Load BroadScan descriptions
    broadscan_descriptions = load_broadscan_descriptions()

    
    # 4. Load LLaMA model
    llm = load_llama_model()

    # 5. Run Refine for all entity types
    refined_descriptions = run_all_refine(
        llm,
        entity_types,
        broadscan_descriptions,
        examples
    )

    # 6. Save clean final descriptions
    final_descriptions = save_final_descriptions()

