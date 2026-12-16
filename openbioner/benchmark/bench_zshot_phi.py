#!/usr/bin/env python3
"""
Named Entity Recognition Evaluation Script

This script evaluates NER models on multiple biomedical datasets using the zshot library.
Supports both OpenBioNER and GLiNER model architectures.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import pandas as pd
import spacy
from datasets import Dataset
from tqdm import tqdm
from dotenv import load_dotenv

# Import zshot components
from zshot import PipelineConfig
from zshot.evaluation.dataset import load_medmentions_zs
from zshot.evaluation.metrics._seqeval._seqeval import Seqeval
from zshot.evaluation.zshot_evaluate import evaluate
from zshot.linker import LinkerGLINER, LinkerSMXM
from zshot.utils.data_models import Entity
from datasets import load_dataset
from huggingface_hub import login

load_dotenv()

login(token=os.getenv("HF_TOKEN"))

with open('data_phi/descriptions/PHI_descriptions_pii-masking-400k-IOB-med.json') as f:
    descriptions_pii_masking_400k = json.load(f)

entities_pii_masking_400k = []
for entity_name, descr in descriptions_pii_masking_400k.items():
    entities_pii_masking_400k.append(Entity(name=entity_name, description=descr.strip(), vocabulary=None))

with open('data/descriptions_physionet-deid-i2b2-2014.json') as f:
    descriptions_phi_deid = json.load(f)

entities_phi_deid = []
for entity_name, descr in descriptions_phi_deid.items():
    entities_phi_deid.append(Entity(name=entity_name, description=descr.strip(), vocabulary=None))



class NEREntityConfig:
    """Configuration class for NER entity definitions."""
    
    # Generic negative examples
    NEG_DESCRIPTION = (
        "Coal, water, oil, etc. are normally used for traditional electricity generation. "
        "However using liquefied natural gas as fuel for joint circulatory electricity generation "
        "has advantages. The chief financial officer is the only one there taking the fall. "
        "It has a very talented team, eh. What will happen to the wildlife? I just tell them, "
        "you've got to change. They're here to stay. They have no insurance on their cars. "
        "What else would you like? Whether holding an international cultural event or setting "
        "the city's cultural policies, she always asks for the participation or input of other "
        "cities and counties."
    )
    
    @classmethod
    def get_openbioner_entities(cls, dataset_name: str) -> List[Entity]:
        """Get entity definitions for OpenBioNER models."""
        if "/" in dataset_name:
            dataset_name = dataset_name.split("/")[-1]

        entities_map = {
            'pii-masking-400k-IOB-med': entities_pii_masking_400k,
            "physionet-deid-i2b2-2014": entities_phi_deid
        }
        return entities_map.get(dataset_name, [])
    
    @classmethod
    def get_gliner_entities(cls, dataset_name: str) -> List[Entity]:
        """Get entity definitions for GLiNER models."""

        entities_map = {
            "physionet-deid-i2b2-2014" : [
                Entity(name='name'),
                Entity(name='date'),
                Entity(name='location'),
                Entity(name='hospital'),
                Entity(name='age'),
                Entity(name='phone'),
                Entity(name='city'),
                Entity(name='profession'),
                Entity(name='state'),
                Entity(name='organization'),
                Entity(name='country'),
                Entity(name='id'),
            ]
        }

        return entities_map.get(dataset_name, [])


class DataProcessor:
    """Handles data loading and preprocessing."""
    
    @staticmethod
    def convert_to_lowercase(example: Dict) -> Dict:
        """Convert NER tags to lowercase for GLiNER models."""
        tokens = example['tokens']
        ner_tags = example['ner_tags']
        converted_tags = [
            (tag[:2] + tag[2:].lower()).replace("_", " ") if tag != 'O' else 'O'
            for tag in ner_tags
        ]
        return {'tokens': tokens, 'ner_tags': converted_tags}
    
    @staticmethod
    def convert_medmentions(example: Dict) -> Dict:
        """Convert MedMentions tags using ID mapping."""
        tokens = example['tokens']
        ner_tags = example['ner_tags']
        converted_tags = [
            (tag[:2] + NEREntityConfig.ID2TAG[tag[2:]]).upper() if tag != 'O' else 'O'
            for tag in ner_tags
        ]
        return {'tokens': tokens, 'ner_tags': converted_tags}
    
    @staticmethod
    def read_dataset(dataset_name: str, data_dir: str = "data/dataset") -> Tuple[List[List[str]], List[List[str]]]:
        """Read dataset from BIO format file."""
        file_path = Path(data_dir) / dataset_name / "test.bio.txt"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
        
        sentences, labels = [], []
        sentence, label = [], []
        
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    if sentence:
                        sentences.append(sentence)
                        labels.append(label)
                        sentence, label = [], []
                else:
                    parts = line.split()
                    if len(parts) >= 2:
                        word, tag = parts[0], parts[1]
                        sentence.append(word)
                        label.append(tag)
        
        # Add final sentence if exists
        if sentence:
            sentences.append(sentence)
            labels.append(label)
        
        return sentences, labels


class NERModelEvaluator:
    """Main class for NER model evaluation."""
    
    def __init__(self, model_name: str, device: str = 'cuda', data_dir: str = "data/dataset"):
        self.model_name = model_name
        self.device = device
        self.data_dir = data_dir
        self.is_openbioner = "openbioner" in model_name.lower() or "biobert" in model_name.lower() or "zeroner" in model_name.lower()
        self.is_gliner = "gliner" in model_name.lower()
        
        # Download spacy model if needed
        try:
            spacy.load("en_core_web_sm")
        except OSError:
            spacy.cli.download("en_core_web_sm")
    
    def get_entities(self, dataset_name: str) -> List[Entity]:
        """Get appropriate entities for the given dataset and model type."""
        if self.is_openbioner:
            return NEREntityConfig.get_openbioner_entities(dataset_name)
        elif self.is_gliner:
            return NEREntityConfig.get_gliner_entities(dataset_name)
        else:
            raise ValueError(f"Unsupported model type: {self.model_name}")
    
    def load_dataset(self, dataset_name: str) -> Dataset:
        """Load and preprocess dataset."""
        if dataset_name == "MedMentions-Rare":
            ds = load_medmentions_zs('test')
            if self.is_gliner:
                ds = ds.map(DataProcessor.convert_medmentions)

        elif "physionet-deid-i2b2-2014":
            ds = load_dataset('alecocc/physionet-deid-i2b2-2014', split="train", trust_remote_code=True)

        elif "pii-masking-400k-IOB-med" in dataset_name:
            ds = load_dataset("alecocc/pii-masking-400k-IOB-med", split="validation")

        else:
            tokens, ner_tags = DataProcessor.read_dataset(dataset_name, self.data_dir)
            df = pd.DataFrame({"tokens": tokens, "ner_tags": ner_tags})
            ds = Dataset.from_pandas(df)
            
            # Filter for rare datasets
            if dataset_name == "JNLPBA-Rare":
                ds = ds.filter(lambda x: sum(1 for el in x['ner_tags'] if el != 'O') > 0)
        
        # Apply GLiNER preprocessing
        if self.is_gliner:
            ds = ds.map(DataProcessor.convert_to_lowercase)
        
        return ds
    
    def create_pipeline(self, entities: List[Entity]) -> spacy.Language:
        """Create spacy pipeline with zshot configuration."""
        nlp = spacy.blank("en")
        
        linker = (LinkerSMXM(model_name=self.model_name) if self.is_openbioner 
                 else LinkerGLINER(model_name=self.model_name))
        
        nlp_config = PipelineConfig(
            linker=linker,
            entities=entities,
            device=self.device
        )
        
        nlp.add_pipe("zshot", config=nlp_config, last=True)
        return nlp
    
    def save_entity_descriptions(self, dataset_name: str, entities: List[Entity], 
                               output_dir: str = "data/descriptions") -> None:
        """Save entity descriptions to file."""
        out_dir = Path(output_dir) / dataset_name
        out_dir.mkdir(parents=True, exist_ok=True)
        
        with open(out_dir / "descriptions.txt", "w", encoding="utf-8") as f:
            for entity in entities:
                f.write(f"{entity.name}\t{entity.description or ''}\n")
    
    def evaluate_dataset(self, dataset_name: str, save_descriptions: bool = False, 
                        mode: bool = "span") -> Dict:
        """Evaluate model on a single dataset."""
        print(f"Evaluating dataset: {dataset_name}")
        
        # Get entities and dataset
        entities = self.get_entities(dataset_name)
        if not entities:
            print(f"Warning: No entities found for dataset {dataset_name}")
            return {}
        
        # Save descriptions if requested
        if save_descriptions:
            self.save_entity_descriptions(dataset_name, entities)
        
        # Load dataset and create pipeline
        ds = self.load_dataset(dataset_name)
        nlp = self.create_pipeline(entities)
        
        print(f"Dataset size: {len(ds)}")
        
        # Evaluate
        results = {}
        
        # Span evaluation
        evaluation = evaluate(nlp, ds, metric=Seqeval(), mode=mode)
        print(f"{mode.title()} evaluation: {evaluation}")
        results[mode] = round(evaluation['linker']['overall_f1_micro'] * 100, 1)
        
        # Token evaluation (optional)
        # if token_eval:
        #     evaluation_tok = evaluate(nlp, ds, metric=Seqeval(), mode="token")
        #     print(f"Token evaluation: {evaluation_tok}")
        #     results['token'] = round(evaluation_tok['linker']['overall_f1_micro'] * 100, 1)
        
        # Clean up
        del nlp
        
        return results
    
    def evaluate_all_datasets(self, datasets: List[str], save_descriptions: bool = False,
                            mode: str = "span", output_file: str = "baselines.jsonl") -> Dict:
        """Evaluate model on all specified datasets."""
        results = {"model": self.model_name, "mode": mode}
        #results_token = {"model": self.model_name, "mode": "token"} if token_eval else None
        
        for dataset_name in tqdm(datasets, desc="Evaluating datasets"):
            try:
                dataset_results = self.evaluate_dataset(
                    dataset_name, save_descriptions, mode=mode
                )
                
                #if 'span' in dataset_results:
                results[dataset_name] = dataset_results[mode]
                
                # if token_eval and 'token' in dataset_results:
                #     results_token[dataset_name] = dataset_results['token']
                    
            except Exception as e:
                print(f"Error evaluating {dataset_name}: {e}")
                continue
        
        # Calculate averages
        valid_scores = [v for k, v in results.items() 
                           if k not in ['model', 'mode'] and isinstance(v, (int, float))]
        if valid_scores:
            results['avg'] = round(sum(valid_scores) / len(valid_scores), 1)
        
        # if token_eval and results_token:
        #     valid_token_scores = [v for k, v in results_token.items() 
        #                         if k not in ['model', 'mode'] and isinstance(v, (int, float))]
        #     if valid_token_scores:
        #         results_token['avg'] = round(sum(valid_token_scores) / len(valid_token_scores), 1)
        
        # Save results
        self.save_results(results, f"results_{mode}_{output_file}")
        # if token_eval and results_token:
        #     self.save_results(results_token, f"results_token_{output_file}")
        
        return {f"{mode}": results}
    
    @staticmethod
    def save_results(results: Dict, filename: str) -> None:
        """Save results to JSON Lines file."""
        with open(filename, 'a', encoding="utf-8") as f:
            json.dump(results, f)
            f.write("\n")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Evaluate NER models on biomedical datasets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        "--model-name", "-m",
        type=str,
        default="disi-unibo-nlp/openbioner-base",
        help="Model name or path to evaluate"
    )
    
    parser.add_argument(
        "--datasets", "-d",
        nargs="+",
        default=['physionet-deid-i2b2-2014'],
        help="Datasets to evaluate on"
    )
    
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/dataset",
        help="Directory containing dataset files"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to run evaluation on"
    )
    
    parser.add_argument(
        "--mode",
        default="span",
        choices=["span", "token"],
        help="Perform span-level or token-level evaluation"
    )
    
    parser.add_argument(
        "--save-descriptions",
        action="store_true",
        help="Save entity descriptions to files"
    )
    
    parser.add_argument(
        "--output-file", "-o",
        type=str,
        default="baselines_PHI.jsonl",
        help="Output file for results"
    )
    
    args = parser.parse_args()
    
    # Validate inputs
    if not args.datasets:
        print("Error: No datasets specified")
        sys.exit(1)
    
    # Create evaluator and run evaluation
    try:
        evaluator = NERModelEvaluator(
            model_name=args.model_name,
            device=args.device,
            data_dir=args.data_dir
        )
        
        print(f"Starting evaluation with model: {args.model_name}")
        print(f"Datasets: {args.datasets}")
        print(f"Device: {args.device}")
        
        results = evaluator.evaluate_all_datasets(
            datasets=args.datasets,
            save_descriptions=args.save_descriptions,
            mode=args.mode,
            output_file=args.output_file
        )
        
        print("\n" + "="*50)
        print("EVALUATION COMPLETE")
        print("="*50)
        print(f"Results: {results[args.mode]}")
        # if args.token_eval:
        #     print(f"Token results: {results['token']}")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()