"""Augmentasi HUMAID-NER proposal v2, sebelum konversi character spans ke BIO.

Adaptasi Python 3, bukan menjalankan server Python 2 TypoGenerator.
Rujukan: Kim, Kim, Kang (2022), doi:10.1016/j.eswa.2022.118217,
dan ncouture/TypoGenerator, commit f3011a5f8c1ace07014e1da43c49b02276729123.
Tiga operasi diimplementasikan ulang; replacement dibatasi tetangga QWERTY.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import shutil
import string

OPERATIONS = ("insertion", "replacement", "deletion")
ALPHABET = string.ascii_lowercase + string.digits
IMPLEMENTATION_VERSION = "proposal_v2"


def keyboard_neighbors():
    # Geometri QWERTY alfanumerik; geometri adalah detail implementasi.
    positions = {}
    for row, (letters, offset) in enumerate((("1234567890", -0.25), ("qwertyuiop", 0), ("asdfghjkl", 0.25), ("zxcvbnm", 0.75))):
        for column, letter in enumerate(letters):
            positions[letter] = (column + offset, row)
    return {
        letter: sorted(other for other, (xx, yy) in positions.items()
                       if other != letter and (x - xx) ** 2 + (y - yy) ** 2 <= 1.6)
        for letter, (x, y) in positions.items()
    }


NEIGHBORS = keyboard_neighbors()


def validate_record(record):
    text = record["text"]
    previous_end = 0
    if record["entity_count"] != len(record["entities"]):
        raise ValueError(f"entity_count tidak cocok: {record['record_id']}")
    for entity in sorted(record["entities"], key=lambda e: (e["start_char"], e["end_char"])):
        start, end = entity["start_char"], entity["end_char"]
        if not (0 <= start < end <= len(text)) or start < previous_end:
            raise ValueError(f"Span tidak valid/overlap: {record['record_id']}: {entity}")
        if text[start:end] != entity["text"]:
            raise ValueError(f"Teks entitas dan offset tidak cocok: {record['record_id']}: {entity}")
        previous_end = end


def candidate_pools(text):
    """Satu edit karakter pada mention terpilih; label tipe tetap.

    Insertion memakai alfabet alfanumerik seperti API rujukan; replacement
    dibatasi tetangga QWERTY. Kandidat mention kosong/tanpa teks ditolak.
    Tidak ada pengecualian tipe NUMBER, URL, atau mention dalam proposal v2.
    """
    pools = {operation: set() for operation in OPERATIONS}
    for i, character in enumerate(text):
        for inserted in ALPHABET:
            pools["insertion"].add(text[:i + 1] + inserted + text[i + 1:])
        for neighbor in NEIGHBORS.get(character.lower(), []):
            replacement = neighbor.upper() if character.isupper() else neighbor
            pools["replacement"].add(text[:i] + replacement + text[i + 1:])
        pools["deletion"].add(text[:i] + text[i + 1:])
    return {operation: sorted(candidate for candidate in values if candidate != text and candidate.strip())
            for operation, values in pools.items()}


def capped_candidates(pools, rng, maximum):
    """Ambil maksimal 10 kandidat total, dengan representasi tiap operasi tersedia."""
    shuffled = {}
    for operation in OPERATIONS:
        values = list(pools[operation])
        rng.shuffle(values)
        shuffled[operation] = values
    chosen = {operation: [] for operation in OPERATIONS}
    while sum(map(len, chosen.values())) < maximum:
        available = [operation for operation in OPERATIONS if shuffled[operation]]
        if not available:
            break
        fewest = min(len(chosen[operation]) for operation in available)
        operation = rng.choice([operation for operation in available if len(chosen[operation]) == fewest])
        chosen[operation].append(shuffled[operation].pop())
    return chosen


def replace_entity(record, entity_index, replacement):
    """Ubah satu mention dan perbarui SEMUA offset yang terdampak."""
    result = copy.deepcopy(record)
    selected = record["entities"][entity_index]
    start, end = selected["start_char"], selected["end_char"]
    delta = len(replacement) - (end - start)
    result["text"] = record["text"][:start] + replacement + record["text"][end:]
    for index, entity in enumerate(result["entities"]):
        if index == entity_index:
            entity["end_char"] += delta
            entity["text"] = replacement
        elif entity["start_char"] >= end:
            entity["start_char"] += delta
            entity["end_char"] += delta
        elif entity["end_char"] > start:
            raise ValueError("Entitas bertumpang tindih; augmentasi dihentikan.")
    result["record_id"] = record["record_id"] + "__typo_" + hashlib.sha256(result["text"].encode("utf-8")).hexdigest()[:16]
    validate_record(result)
    return result


def augment_record(record, seed, maximum=10):
    validate_record(record)
    if not record["entities"]:
        return None, {"reason": "no_entities", "source_record_id": record["record_id"]}
    entropy = f"{seed}\0{record['record_id']}".encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(entropy).digest()[:16], "big"))
    entity_index = rng.choice(list(range(len(record["entities"]))))
    entity = record["entities"][entity_index]
    candidates = capped_candidates(candidate_pools(entity["text"]), rng, maximum)
    available = [operation for operation in OPERATIONS if candidates[operation]]
    if not available:
        return None, {"reason": "no_valid_candidate", "source_record_id": record["record_id"]}
    # Selective resampling: bobot strata SAMA (1:1:1), lalu kandidat acak.
    # Bila sebuah strata kosong, resampling menggunakan strata valid yang ada.
    # Jumlah akhir tidak dipaksa persis sama dan tidak bergantung hasil tweet lain.
    operation = rng.choices(available, weights=[1.0] * len(available), k=1)[0]
    replacement = rng.choice(candidates[operation])
    result = replace_entity(record, entity_index, replacement)
    result.update(source_record_id=record["record_id"], is_augmented=True,
                  typo_operation=operation, typo_entity_index=entity_index)
    audit = {"source_record_id": record["record_id"], "augmented_record_id": result["record_id"],
             "selected_entity_index": entity_index, "entity_type": entity["entity_type"],
             "operation": operation, "before": entity["text"], "after": replacement,
             "length_delta": len(replacement) - len(entity["text"]), "candidates": candidates,
             "available_strata": available, "stratum_weights": {op: 1 for op in available}}
    return result, audit


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    source = args.input_dir.resolve(strict=True)
    output = args.output_dir.resolve()
    if output.exists():
        raise ValueError(f"Folder output sudah ada. Gunakan nama folder baru: {output}")
    if not 3 <= args.max_candidates <= 10:
        raise ValueError("--max-candidates harus antara 3 dan 10.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit harus positif.")
    files = {split: source / f"{split}.parquet" for split in ("train", "validation", "test")}
    source_hashes = {split: checksum(path) for split, path in files.items()}
    input_counts = {split: pq.ParquetFile(path).metadata.num_rows for split, path in files.items()}
    table = pq.read_table(files["train"])
    all_rows = table.to_pylist()
    # Pembentukan typo hanya menggunakan train. Validation/test hanya dihitung
    # metadata/checksum dan disalin utuh; teks/labelnya tidak dipakai sampling.
    rows = all_rows if args.limit is None else all_rows[:args.limit]
    originals, augmented, audits = [], [], []
    operations, skipped, types = Counter(), Counter(), Counter()
    for number, row in enumerate(rows, 1):
        validate_record(row)
        original = copy.deepcopy(row)
        original.update(source_record_id=row["record_id"], is_augmented=False,
                        typo_operation="original", typo_entity_index=None)
        originals.append(original)
        new_row, audit = augment_record(row, args.seed, args.max_candidates)
        if new_row is None:
            skipped[audit["reason"]] += 1
        else:
            augmented.append(new_row)
            audits.append(audit)
            operations[audit["operation"]] += 1
            types[audit["entity_type"]] += 1
        if number % 1000 == 0:
            print(f"Diproses {number}/{len(rows)}; typo valid: {len(augmented)}", flush=True)
    schema = table.schema
    for field in (pa.field("source_record_id", pa.string(), nullable=False),
                  pa.field("is_augmented", pa.bool_(), nullable=False),
                  pa.field("typo_operation", pa.string(), nullable=False),
                  pa.field("typo_entity_index", pa.int32())):
        if field.name in schema.names:
            raise ValueError("Input sudah mempunyai metadata augmentasi: " + field.name)
        schema = schema.append(field)
    combined = originals + augmented
    ids = [row["record_id"] for row in combined]
    if len(ids) != len(set(ids)):
        raise ValueError("record_id duplikat pada hasil.")
    # Verifikasi sumber tidak berubah selama proses; hasil selalu ditulis terpisah.
    if any(checksum(files[split]) != source_hashes[split] for split in files):
        raise ValueError("File sumber berubah selama augmentasi.")
    output.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(combined, schema=schema), output / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(augmented, schema=schema), output / "train_typo_only.parquet", compression="zstd")
    for split in ("validation", "test"):
        shutil.copy2(files[split], output / f"{split}.parquet")
        if checksum(output / f"{split}.parquet") != source_hashes[split]:
            raise ValueError("Salinan held-out tidak identik: " + split)
    for filename in ("descriptions.json", "label_definitions.json", "schema.json", "LICENSE.md", "CITATION.cff"):
        if (source / filename).is_file():
            shutil.copy2(source / filename, output / filename)
    (output / "schema.json").write_text(json.dumps({"format":"Apache Parquet", "offset_convention":"zero-based Unicode code points; end-exclusive", "arrow_schema":str(schema)}, indent=2), encoding="utf-8")
    with (output / "typo_audit.jsonl").open("w", encoding="utf-8") as stream:
        for audit in audits:
            stream.write(json.dumps(audit, ensure_ascii=False) + "\n")
    report = {"implementation_version": IMPLEMENTATION_VERSION,
              "source": str(source), "seed": args.seed, "preview": args.limit is not None,
              "max_candidates_per_selected_entity": args.max_candidates,
              "input_split_rows": input_counts, "processed_train_rows": len(rows),
              "augmented_rows": len(augmented), "combined_train_rows": len(combined),
              "skipped": dict(skipped), "operations": dict(operations),
              "augmented_entity_types": dict(types), "input_sha256": source_hashes,
              "validation_test_unchanged": True,
              "heldout_content_used_for_augmentation": False,
              "selection_policy": "uniform entity from all reference spans; equal-weight available operation strata, then uniform candidate",
              "operation_weights": {op: 1 for op in OPERATIONS},
              "validity_rules": ["valid nonoverlapping source spans", "nonempty changed mention", "unique candidates within each operation", "validate every resulting entity span"],
              "references": ["https://doi.org/10.1016/j.eswa.2022.118217", "https://github.com/ncouture/TypoGenerator"],
              "reference_repository_commit": "f3011a5f8c1ace07014e1da43c49b02276729123",
              "implementation": "Independent Python 3 implementation of insertion/deletion and QWERTY-neighbor replacement; proposal adaptation, not full weak-label mining pipeline",
              "pyarrow_version": pa.__version__}
    (output / "augmentation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print("SELESAI. Dataset hasil: " + str(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=IMPLEMENTATION_VERSION)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Preview: proses N baris train pertama.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
