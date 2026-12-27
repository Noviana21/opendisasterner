"""Fit saved proposal/RAG descriptions to BERTweet using CPU generation."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import generate_rag_from_proposal as proposal
import prepare_rag_descriptions as rag


def grammar_for(stage, label):
    rules = proposal.output_grammar(stage, label)
    if stage != "broadscan":
        return rules.replace("{39,119}", "{39}")  # Exactly 40 words.
    compact_views = (
        r'views ::= "{" ws "\"general\"" ws ":" ws string ws "," '
        r'ws "\"disaster response\"" ws ":" ws string ws "}"'
    )
    return "\n".join(
        compact_views if line.startswith("views ::=") else line
        for line in rules.splitlines()
    )


def validate(raw, stage, label, tokenizer, cap):
    if stage == "broadscan":
        views = proposal.parse_broadscan(raw, label)
        if set(views) != {"general", "disaster response"}:
            raise ValueError("Use exactly general and disaster response views.")
        description = " ".join(f"{k}: {v}" for k, v in views.items())
    else:
        views = None
        description = proposal.parse_single(raw)
        if len(description.split()) != 40:
            raise ValueError("Write exactly 40 words, including examples.")
    if "###" in description:
        raise ValueError("Do not copy ### markers into the description body.")
    length = len(tokenizer.tokenize(description))
    if length > cap:
        raise ValueError(
            f"Got {length} BERTweet subtokens; the limit is {cap}. "
            "Rewrite with shorter common words and fewer commas."
        )
    return description, views, length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-dir", "output-dir", "work-dir", "llm-model", "ner-tokenizer"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--context", type=int, default=16384)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attempts", type=int, default=8)
    args = parser.parse_args()
    if min(args.context, args.threads, args.attempts) <= 0:
        parser.error("context, threads, and attempts must be positive.")
    if args.output_dir.exists():
        raise FileExistsError("Use a new output directory; existing results are preserved.")

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    cap, sequence_length = 48, 128
    manifest = proposal.read(args.source_dir / "description_manifest.json")
    audit_path = args.source_dir / "description_audit.json"
    source_audit = proposal.read(audit_path)
    lookup = {(item["phase"], item["label"]): item for item in source_audit}
    stages = ("broadscan", "refine", "inference")
    expected = {(stage, label) for stage in stages for label in rag.LABELS}
    if (
        not manifest.get("rag_applied")
        or len(source_audit) != 30
        or set(lookup) != expected
        or Path(manifest["refine_and_inference_examples_source"]).name != "train.parquet"
        or any(not manifest["examples"].get(label) for label in rag.LABELS)
    ):
        raise ValueError("Expected complete proposal output with original-train examples.")

    tokenizer = rag.ner_tokenizer(args.ner_tokenizer)
    special_count = tokenizer.num_special_tokens_to_add(pair=True)
    config = proposal.read(args.ner_tokenizer / "config.json")
    if (
        tokenizer.__class__.__name__ != "BertweetTokenizer"
        or special_count != 4
        or config.get("max_position_embeddings") != 130
        or config.get("pad_token_id") != 1
    ):
        raise ValueError("This fitting policy is for the local 128-token BERTweet checkpoint.")
    model_path = args.llm_model.resolve(strict=True)
    identity = {
        "path": str(model_path), "bytes": model_path.stat().st_size,
        "mtime_ns": model_path.stat().st_mtime_ns,
    }
    if identity["bytes"] != manifest["teacher"]["bytes"]:
        raise ValueError("Use the same LLaMA GGUF as the source generation.")
    cache_dir = args.work_dir / "bertweet_fit_cache_v1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    llm = None

    def ask(prompt, rules, seed):
        nonlocal llm
        sampling = dict(
            temperature=0.5, top_p=1.0, top_k=0, min_p=0.0,
            typical_p=1.0, repeat_penalty=1.0, frequency_penalty=0.0,
            presence_penalty=0.0, seed=seed, max_tokens=384,
        )
        material = ["bertweet_fit_v1", identity, proposal.SYSTEM,
                    prompt, rules, sampling, args.context]
        key = hashlib.sha256(json.dumps(
            material, sort_keys=True, ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
        path = cache_dir / (key + ".json")
        if path.is_file():
            return proposal.read(path), key
        if llm is None:
            llm = rag.LocalLlama(args)  # n_gpu_layers=0, offload_kqv=False.
        prompt_tokens = len(llm.model.tokenize(
            (proposal.SYSTEM + prompt).encode("utf-8")
        ))
        if prompt_tokens + sampling["max_tokens"] + 256 > args.context:
            raise ValueError("Prompt exceeds context; nothing was silently dropped.")
        from llama_cpp import LlamaGrammar
        response = llm.model.create_chat_completion(
            messages=[{"role": "system", "content": proposal.SYSTEM},
                      {"role": "user", "content": prompt}],
            grammar=LlamaGrammar.from_string(rules, verbose=False), **sampling,
        )["choices"][0]
        value = {"response": response["message"]["content"],
                 "finish_reason": response.get("finish_reason"), "seed": seed}
        proposal.write(path, value)
        return value, key

    descriptions, views, audit, budget = {}, {}, [], {}
    try:
        for stage_index, stage in enumerate(stages):
            print(f"========== FIT {stage.upper()} ==========", flush=True)
            descriptions[stage], budget[stage] = {}, {}
            for position, label in enumerate(rag.LABELS):
                source = lookup[(stage, label)]
                prompt = proposal.make_prompt(
                    stage, label, source["retrieved"], manifest["examples"][label]
                )
                prompt += (
                    "\n\nBERTweet input length requirement: "
                    f"the complete description must fit {cap} BERTweet subtokens. "
                    "Use short, common English words. Copy no ### markers from examples. "
                )
                if stage == "broadscan":
                    prompt += (
                        "Return exactly two concise views: general and disaster response. "
                        "Use about 8 to 12 words per view. Both view names and their "
                        "descriptions count towards the total length limit."
                    )
                else:
                    prompt += (
                        "Write exactly 40 words, which is within the required 40 to "
                        "120 words. Include short examples. Use the prefix once."
                    )
                rules = grammar_for(stage, label)
                for attempt in range(args.attempts):
                    seed = args.seed + 70000 + stage_index * 1000 + position + attempt * 10000
                    value, key = ask(prompt, rules, seed)
                    try:
                        if value.get("finish_reason") == "length":
                            raise ValueError("Incomplete response: token limit reached.")
                        description, label_views, count = validate(
                            value["response"], stage, label, tokenizer, cap
                        )
                        break
                    except (ValueError, SyntaxError) as error:
                        print(f"Rejected {stage}/{label} {attempt + 1}/{args.attempts}: {error}", flush=True)
                        if attempt + 1 == args.attempts:
                            raise ValueError(
                                f"{stage}/{label} did not fit. Cached responses are saved; "
                                "rerun with --attempts 16. NER training must wait."
                            ) from error
                        prompt += f"\nValidation feedback: {error} Regenerate the complete answer."
                descriptions[stage][label] = description
                if label_views is not None:
                    views[label] = label_views
                budget[stage][label] = {
                    "words": len(description.split()), "subtokens": count,
                    "fits_current_description_cap": True,
                    "text_budget_at_current_sequence_length": sequence_length - count - special_count,
                }
                audit.append(dict(
                    phase=stage, label=label, description=description,
                    prompt=prompt, raw_response=value["response"], cache_key=key,
                    seed=seed, subtokens=count, retrieved=source["retrieved"],
                    used_support_ids_not_claimed=True,
                ))
                print(f"{stage}: {label}, {count} subtokens", flush=True)
    finally:
        if llm is not None:
            llm.model.close()

    for stage, values in descriptions.items():
        proposal.write(args.output_dir / f"descriptions_{stage}.json", values)
    proposal.write(args.output_dir / "descriptions_broadscan_views.json", views)
    proposal.write(args.output_dir / "description_audit.json", audit)
    manifest.update(
        source_proposal_output=str(args.source_dir.resolve()),
        source_audit_sha256=hashlib.sha256(audit_path.read_bytes()).hexdigest(),
        teacher=identity, temperature=0.5, top_p=1.0, seed=args.seed,
        length_adaptation="Regenerated: two concise BroadScan views; 40-word single views.",
        description_max_subtokens=cap, original_teacher_outputs_preserved=True,
        description_shortened_or_truncated=False,
        description_regenerated_for_length=True, token_truncation_applied=False,
        gpu_layers=0,
    )
    proposal.write(args.output_dir / "description_manifest.json", manifest)
    proposal.write(args.output_dir / "token_budget_report.json", dict(
        current_max_description_tokens=cap,
        current_max_sequence_length=sequence_length,
        fits_description_cap_and_leaves_text_room=True,
        per_stage=budget, training_ready_not_established=True,
        note="Description lengths pass; sentence preprocessing and a NER pilot are still required.",
    ))
    print("Saved:", args.output_dir)
    print("Fits current description cap: True")


if __name__ == "__main__":
    main()
