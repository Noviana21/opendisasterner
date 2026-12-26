"""Revise selected descriptions with the SAME local teacher and retrieved facts.

Preserves the original RAG directory and writes a new reviewed version.
No new fact extraction/indexing or embedding model load is needed.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

FEEDBACK = {
    "LOCATION": (
        "Define geographic references such as places, areas or addresses. "
        "Hazard, event and impact are NOT entity types to list as the "
        "LOCATION definition. Disaster scenarios may provide context only."
    ),
    "DISPLACED": (
        "Define evacuation/displacement expressions. Include natural-disaster "
        "evacuation or displacement; do not restrict the type to conflict, "
        "persecution or human-rights violations. Preserve the annotation meaning."
    ),
    "ORGANIZATION": (
        "Define NAMED organizations mentioned in disaster texts. "
        "Do not define disaster types, generic humanitarian activities "
        "or generic assistance as the entity category."
    ),
    "PERSON": (
        "Define a NAMED individual. Include named victims, witnesses, "
        "responders or others in the text; do not restrict the type to "
        "officials or disaster-management personnel. "
        "A generic role is not itself a named person."
    ),
    "NUMBER": (
        "Define a standalone numerical expression. Do not restrict the "
        "category to numbers of people, deaths or injuries; it also covers "
        "other quantities according to the supplied annotation meaning."
    ),
    "RESCUE": (
        "Define an active emergency/rescue operation. Generic disaster "
        "response or risk management alone is too broad; keep the specific "
        "operational entity meaning."
    ),
}

STAGES = ["broadscan", "refine", "inference"]

REVIEW_LABELS = {
    "broadscan": list(FEEDBACK),
    "refine": [
        label for label in FEEDBACK if label != "RESCUE"
    ],
    "inference": [
        "DISPLACED", "ORGANIZATION", "PERSON", "NUMBER"
    ],
}


def review(args):
    from prepare_rag_descriptions import (
        LABELS,
        LocalLlama,
        ner_tokenizer,
        read_json,
        write_json,
        check_description_response,
        description_response_schema,
    )

    if args.output_dir.exists():
        raise FileExistsError(
            "Choose a new reviewed-description directory."
        )

    manifest = read_json(
        args.input_dir / "description_manifest.json"
    )

    if not manifest.get("rag_applied"):
        raise ValueError(
            "Expected the completed RAG description directory."
        )

    definitions = read_json(args.label_definitions)
    meanings = {
        entry["code"]: entry["description"]
        for entry in definitions["entity_types"]
    }

    descriptions = {
        stage: read_json(
            args.input_dir / f"descriptions_{stage}.json"
        )
        for stage in STAGES
    }

    if (
        any(
            set(values) != set(LABELS)
            for values in descriptions.values()
        )
        or set(meanings) != set(LABELS)
    ):
        raise ValueError(
            "Review requires the ten-type HUMAID schema."
        )

    audit = read_json(
        args.input_dir / "description_audit.json"
    )

    lookup = {
        (entry["phase"], entry["label"]): index
        for index, entry in enumerate(audit)
    }

    if len(lookup) != 30:
        raise ValueError(
            "Expected one audit entry per type/stage."
        )

    tokenizer = ner_tokenizer(args.ner_tokenizer)
    llm = LocalLlama(args)

    if llm.identity["bytes"] != manifest["teacher"]["bytes"]:
        raise ValueError(
            "Teacher differs in size from the original run; "
            "use the original GGUF."
        )

    revised = []

    for stage_index, stage in enumerate(STAGES):
        for label in REVIEW_LABELS[stage]:
            position = LABELS.index(label)
            previous = audit[lookup[(stage, label)]]

            facts = previous["retrieved"]
            allowed = {entry["id"] for entry in facts}
            schema = description_response_schema(allowed)

            stage_rule = {
                "broadscan": (
                    "A concise multi-view description across disaster scenarios."
                ),
                "refine": (
                    "A concise single-view description of a typical "
                    "disaster-domain use."
                ),
                "inference": (
                    "A concise single-view description matching "
                    "the dataset annotation convention."
                ),
            }[stage]

            task = (
                "Revise one English NER TYPE description. "
                "The annotation meaning is authoritative. "
                "Use retrieved facts only when relevant to this type; "
                "do not copy unrelated categories or replace the type "
                "meaning with a disaster-response activity. "
                + stage_rule
                + " Aim for at most 25 words. "
                "Return {description:string,"
                "support_ids:[retrieved IDs actually used]}."
            )

            payload = {
                "label": label,
                "annotation_meaning": meanings[label],
                "review_feedback": FEEDBACK[label],
                "previous_description": descriptions[stage][label],
                "facts": facts,
                "broadscan_description": (
                    descriptions["broadscan"].get(label)
                    if stage != "broadscan"
                    else None
                ),
                "refine_description": (
                    descriptions["refine"].get(label)
                    if stage == "inference"
                    else None
                ),
                "train_examples": (
                    manifest["examples"][label]
                    if stage == "inference"
                    else []
                ),
            }

            accepted = None
            errors = []

            for attempt in range(3):
                seed = (
                    args.seed
                    + 30000
                    + stage_index * 1000
                    + position
                    + attempt * 10000
                )

                result = llm.ask(
                    task,
                    payload,
                    seed=seed,
                    top_p=1.0,
                    max_tokens=512,
                    response_schema=schema,
                )

                description, support, count, errors = (
                    check_description_response(
                        result,
                        allowed,
                        tokenizer,
                        args.max_description_tokens,
                    )
                )

                if not errors:
                    accepted = description.strip()
                    break

                payload["validation_feedback"] = {
                    "errors": errors,
                    "allowed_support_ids": sorted(allowed),
                }

            if accepted is None:
                raise ValueError(
                    f"Review failed for {stage}/{label}: {errors}; "
                    "raw responses remain cached."
                )

            old = descriptions[stage][label]
            descriptions[stage][label] = accepted

            entry = copy.deepcopy(previous)
            entry.update(
                description=accepted,
                support_ids=support,
                subtokens=count,
                attempts_used=attempt + 1,
                response_schema_constrained=True,
                semantic_review={
                    "feedback": FEEDBACK[label],
                    "previous_description": old,
                    "seed": seed,
                    "method": (
                        "same local teacher, existing retrieved facts"
                    ),
                },
            )

            audit[lookup[(stage, label)]] = entry

            revised.append(
                {
                    "phase": stage,
                    "label": label,
                    "subtokens": count,
                }
            )

            print(
                f"Reviewed {stage}: {label}, {count} subtokens",
                flush=True,
            )

    for stage, values in descriptions.items():
        if any(
            len(tokenizer.tokenize(value))
            > args.max_description_tokens
            for value in values.values()
        ):
            raise ValueError(
                "An unchanged/revised description exceeds "
                "the chosen token limit."
            )

    for stage, values in descriptions.items():
        write_json(
            args.output_dir / f"descriptions_{stage}.json",
            values,
        )

    write_json(
        args.output_dir / "description_audit.json",
        audit,
    )

    manifest["semantic_review"] = {
        "source_dir": str(args.input_dir.resolve()),
        "teacher": llm.identity,
        "reviewed_entries": revised,
        "temperature": 0.5,
        "top_p": 1.0,
        "context_tokens": args.context,
        "cpu_threads": args.threads,
        "base_seed": args.seed,
        "retrieval_recomputed": False,
        "feedback": FEEDBACK,
        "meaning_checked_automatically": False,
        "note": (
            "Annotation-guided revision with the same LLaMA teacher. "
            "User still needs to inspect the final wording."
        ),
    }

    manifest["description_max_subtokens"] = (
        args.max_description_tokens
    )

    write_json(
        args.output_dir / "description_manifest.json",
        manifest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path("data/rag_work_seed42"),
    )
    parser.add_argument(
        "--label-definitions",
        type=Path,
        default=Path("data/label_definitions.json"),
    )
    parser.add_argument("--llm-model", type=Path, required=True)
    parser.add_argument("--ner-tokenizer", type=Path, required=True)
    parser.add_argument(
        "--max-description-tokens",
        type=int,
        default=48,
    )
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    if min(
        args.max_description_tokens,
        args.context,
        args.threads,
    ) < 1:
        parser.error("Numeric limits must be positive.")

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    review(args)


if __name__ == "__main__":
    main()