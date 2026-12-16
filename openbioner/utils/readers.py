import os

# tambahan
import re

import pandas as pd
# ---------------------------------------------------------

import spacy
from nltk.tokenize import sent_tokenize

from openbioner.utils.wrappers import Token

ontonotes_splits = {"train_types": ['ORG', 'GPE', 'DATE', 'PERSON'],
                    "dev_types": ['ORDINAL', 'EVENT', 'PERCENT', 'PRODUCT', 'LAW', 'NORP', 'MONEY'],
                    "test_types": ['LOC', 'FAC', 'TIME', 'QUANTITY', 'LANGUAGE', 'CARDINAL', 'WORK_OF_ART']}

medmentions_splits = {
    "train_types": ['Biologic_Function', 'Chemical', 'Health_Care_Activity', 'Anotomical_Structure', "Finding",
                    "Spatial_Concept", "Intellectual_Product", "Research_Activity", 'Medical_Device', 'Eukaryote',
                    'Population_Group'],
    "dev_types": ['Biomedical_Occupation_or_Discipline', 'Virus', 'Clinical_Attribute', 'Injury_or_Poisoning',
                  'Organization'],
    "test_types": ['Body_System', 'Food', 'Body_Substance', 'Bacterium', 'Professional_or_Occupational_Group']}


def get_zero_shot_splits(dataset):
    if dataset == "medmentions" or dataset == "MedMentions-Rare":
        return medmentions_splits["train_types"], medmentions_splits["dev_types"], medmentions_splits["test_types"]
    elif dataset == "ontonotes":
        return ontonotes_splits["train_types"], ontonotes_splits["dev_types"], ontonotes_splits["test_types"]
    elif dataset == "JNLPBA-ZS":
        return ['PROTEIN', 'CELL_TYPE', 'DNA'], [], ['CELL_LINE', 'RNA']
    elif dataset == "bc5cdr-ZS":
        return ['CHEMICAL'], [], ['DISEASE']
    elif dataset == "bc2gm":
        return ['GENE'], ['GENE'], ['GENE']
    elif dataset == "supervised":
        return ['DISEASE', 'CHEMICAL', 'GENE', 'CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA', 'ANATOMY'],['DISEASE'], ['DISEASE'] #['DISEASE', 'CHEMICAL', 'GENE', 'CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA', 'ANATOMY'],['DISEASE', 'CHEMICAL', 'GENE', 'CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA', 'ANATOMY']
    elif dataset == "Combined":
        return ['ACTOR', 'AMENITY', 'ANATOMY', 'ANIMAL', 'APPLICATION', 'AREA', 'ASTRONOMICAL_OBJECT', 'AVERAGE_RATINGS', 'BIOLOGY', 'BIOMEDICAL', 'BRAND_OF_VEHICLE', 'BUS', 'CARDINAL', 'CHARACTER', 'CHEMICAL', 'COLOR_OF_VEHICLE', 'CONCEPT_OR_PRINCIPLE', 'CORPORATION', 'COUPE', 'CREATIVE_WORK', 'CUISINE', 'DATE', 'DIRECTOR', 'DISEASE', 'DISH', 'ELSE', 'ENABLING_TECHNOLOGY', 'ENGINEERING_FEATURE', 'ESTATE_CAR', 'EVENT', 'EXACT_LOCATION', 'FACILITY', 'FOOD', 'GENE', 'GENRE', 'GEOGRAPHICAL_PHENOMENON', 'GEOGRAPHICAL_SOCIAL_POLITICAL', 'GROUP', 'HATCHBACK', 'HOURS', 'INSTRUMENT', 'LANGUAGE', 'LAW', 'LOCATION', 'MACHANICAL_PROPERTY', 'MACHINE_OR_EQUIPMENT', 'MANUFACTURING_PROCESS', 'MANUFACTURING_STANDARD', 'MATERIAL', 'MEDIA', 'MONEY', 'MOTORCYCLE', 'MPV', 'MYTHICAL_FIGURE', 'NATIONAL_RELIGIOUS_POLITICAL', 'ORDINAL', 'ORGANIZATION', 'ORIENTATION_OF_VEHICLE', 'PERCENT', 'PERSON', 'PLANT', 'PLOT', 'POSITION_OF_VEHICLE', 'PRICE', 'PROCESS_CHARACTERIZATION', 'PROCESS_PARAMETER', 'PRODUCT', 'QUANTITY', 'RATING', 'RECHARGE', 'RESTAURANT_NAME', 'REVIEW', 'RIVER', 'ROAD', 'ROADSTER', 'SEDAN', 'SONG', 'SPORT', 'SPORTS_CAR', 'SUV', 'TIME', 'TITLE', 'TRAILER', 'TRUCK', 'VAN', 'VEHICLE', 'VEHICLE_MODEL', 'VEHICLE_RANGE', 'VEHICLE_TYPE', 'VEHICLE_VELOCITY', 'VINTAGE_CAR', 'WORK_OF_ART', 'YEAR'], [], []
    elif dataset == "CoNLL_2003":
        return ['ELSE', 'LOCATION', 'ORGANIZATION', 'PERSON'], ['ELSE', 'LOCATION', 'ORGANIZATION', 'PERSON'], ['ELSE', 'LOCATION', 'ORGANIZATION', 'PERSON']
    elif dataset == "MultiNERD":
        return ['ANIMAL', 'ASTRONOMICAL_OBJECT', 'BIOLOGY', 'DISEASE', 'EVENT', 'FOOD', 'GEOGRAPHICAL_PHENOMENON', 'INSTRUMENT', 'LOCATION', 'MEDIA', 'MYTHICAL_FIGURE', 'ORGANIZATION', 'PERSON', 'PLANT', 'TIME', 'VEHICLE'], ['ANIMAL', 'ASTRONOMICAL_OBJECT', 'BIOLOGY', 'DISEASE', 'EVENT', 'FOOD', 'GEOGRAPHICAL_PHENOMENON', 'INSTRUMENT', 'LOCATION', 'MEDIA', 'MYTHICAL_FIGURE', 'ORGANIZATION', 'PERSON', 'PLANT', 'TIME', 'VEHICLE'], ['ANIMAL', 'ASTRONOMICAL_OBJECT', 'BIOLOGY', 'DISEASE', 'EVENT', 'FOOD', 'GEOGRAPHICAL_PHENOMENON', 'INSTRUMENT', 'LOCATION', 'MEDIA', 'MYTHICAL_FIGURE', 'ORGANIZATION', 'PERSON', 'PLANT', 'TIME', 'VEHICLE']
    elif dataset == "Ontonotes":
        return ['CARDINAL', 'DATE', 'EVENT', 'FACILITY', 'GEOGRAPHICAL_SOCIAL_POLITICAL', 'LANGUAGE', 'LAW', 'LOCATION', 'MONEY', 'NATIONAL_RELIGIOUS_POLITICAL', 'ORDINAL', 'ORGANIZATION', 'PERCENT', 'PERSON', 'PRODUCT', 'QUANTITY', 'TIME', 'WORK_OF_ART'], ['CARDINAL', 'DATE', 'EVENT', 'FACILITY', 'GEOGRAPHICAL_SOCIAL_POLITICAL', 'LANGUAGE', 'LAW', 'LOCATION', 'MONEY', 'NATIONAL_RELIGIOUS_POLITICAL', 'ORDINAL', 'ORGANIZATION', 'PERCENT', 'PERSON', 'PRODUCT', 'QUANTITY', 'TIME', 'WORK_OF_ART'], ['CARDINAL', 'DATE', 'EVENT', 'FACILITY', 'GEOGRAPHICAL_SOCIAL_POLITICAL', 'LANGUAGE', 'LAW', 'LOCATION', 'MONEY', 'NATIONAL_RELIGIOUS_POLITICAL', 'ORDINAL', 'ORGANIZATION', 'PERCENT', 'PERSON', 'PRODUCT', 'QUANTITY', 'TIME', 'WORK_OF_ART']
    elif dataset == "PolyglotNER":
        return ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON']
    elif dataset == "WikiANN":
        return ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON']
    elif dataset == "WikiNeural":
        return ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON']
    elif dataset == "AnatEM":
        return ['ANATOMY'], ['ANATOMY'], ['ANATOMY']
    elif dataset == "FabNER":
        return ['APPLICATION', 'BIOMEDICAL', 'CONCEPT_OR_PRINCIPLE', 'ENABLING_TECHNOLOGY', 'ENGINEERING_FEATURE', 'MACHANICAL_PROPERTY', 'MACHINE_OR_EQUIPMENT', 'MANUFACTURING_PROCESS', 'MANUFACTURING_STANDARD', 'MATERIAL', 'PROCESS_CHARACTERIZATION', 'PROCESS_PARAMETER'], ['APPLICATION', 'BIOMEDICAL', 'CONCEPT_OR_PRINCIPLE', 'ENABLING_TECHNOLOGY', 'ENGINEERING_FEATURE', 'MACHANICAL_PROPERTY', 'MACHINE_OR_EQUIPMENT', 'MANUFACTURING_PROCESS', 'MANUFACTURING_STANDARD', 'MATERIAL', 'PROCESS_CHARACTERIZATION', 'PROCESS_PARAMETER'], ['APPLICATION', 'BIOMEDICAL', 'CONCEPT_OR_PRINCIPLE', 'ENABLING_TECHNOLOGY', 'ENGINEERING_FEATURE', 'MACHANICAL_PROPERTY', 'MACHINE_OR_EQUIPMENT', 'MANUFACTURING_PROCESS', 'MANUFACTURING_STANDARD', 'MATERIAL', 'PROCESS_CHARACTERIZATION', 'PROCESS_PARAMETER']
    elif dataset == "HarveyNER":
        return ['AREA', 'EXACT_LOCATION', 'RIVER', 'ROAD'], ['AREA', 'EXACT_LOCATION', 'RIVER', 'ROAD'], ['AREA', 'EXACT_LOCATION', 'RIVER', 'ROAD']
    elif dataset == "Broad_Tweet_Corpus":
        return ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON'], ['LOCATION', 'ORGANIZATION', 'PERSON']
    elif dataset == "TweetNER7":
        return ['CORPORATION', 'CREATIVE_WORK', 'EVENT', 'GROUP', 'LOCATION', 'PERSON', 'PRODUCT'], ['CORPORATION', 'CREATIVE_WORK', 'EVENT', 'GROUP', 'LOCATION', 'PERSON', 'PRODUCT'], ['CORPORATION', 'CREATIVE_WORK', 'EVENT', 'GROUP', 'LOCATION', 'PERSON', 'PRODUCT']
    elif dataset == "FindVehicle":
        return ['BRAND_OF_VEHICLE', 'BUS', 'COLOR_OF_VEHICLE', 'COUPE', 'ESTATE_CAR', 'HATCHBACK', 'MOTORCYCLE', 'MPV', 'ORIENTATION_OF_VEHICLE', 'POSITION_OF_VEHICLE', 'RECHARGE', 'ROADSTER', 'SEDAN', 'SPORT', 'SPORTS_CAR', 'SUV', 'TRUCK', 'VAN', 'VEHICLE_MODEL', 'VEHICLE_RANGE', 'VEHICLE_TYPE', 'VEHICLE_VELOCITY', 'VINTAGE_CAR'], ['BRAND_OF_VEHICLE', 'BUS', 'COLOR_OF_VEHICLE', 'COUPE', 'ESTATE_CAR', 'HATCHBACK', 'MOTORCYCLE', 'MPV', 'ORIENTATION_OF_VEHICLE', 'POSITION_OF_VEHICLE', 'RECHARGE', 'ROADSTER', 'SEDAN', 'SPORT', 'SPORTS_CAR', 'SUV', 'TRUCK', 'VAN', 'VEHICLE_MODEL', 'VEHICLE_RANGE', 'VEHICLE_TYPE', 'VEHICLE_VELOCITY', 'VINTAGE_CAR'], ['BRAND_OF_VEHICLE', 'BUS', 'COLOR_OF_VEHICLE', 'COUPE', 'ESTATE_CAR', 'HATCHBACK', 'MOTORCYCLE', 'MPV', 'ORIENTATION_OF_VEHICLE', 'POSITION_OF_VEHICLE', 'RECHARGE', 'ROADSTER', 'SEDAN', 'SPORT', 'SPORTS_CAR', 'SUV', 'TRUCK', 'VAN', 'VEHICLE_MODEL', 'VEHICLE_RANGE', 'VEHICLE_TYPE', 'VEHICLE_VELOCITY', 'VINTAGE_CAR']
    elif dataset == "ncbi":
        return ['DISEASE'], ['DISEASE'], ['DISEASE']
    elif dataset == "JNLPBA":
        return ['CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA'], ['CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA'], ['CELL_LINE', 'CELL_TYPE', 'DNA', 'PROTEIN', 'RNA']
    elif dataset == "bc4chemd":
        return ['CHEMICAL'], ['CHEMICAL'], ['CHEMICAL']
    elif dataset == "bc5cdr":
        return ['CHEMICAL', 'DISEASE'], ['CHEMICAL', 'DISEASE'], ['CHEMICAL', 'DISEASE']
    elif dataset == "mit-movie":
      return ['ACTOR', 'AVERAGE_RATINGS', 'CHARACTER', 'DIRECTOR', 'GENRE', 'PLOT', 'RATING', 'REVIEW', 'SONG', 'TITLE', 'TRAILER', 'YEAR'], ['ACTOR', 'AVERAGE_RATINGS', 'CHARACTER', 'DIRECTOR', 'GENRE', 'PLOT', 'RATING', 'REVIEW', 'SONG', 'TITLE', 'TRAILER', 'YEAR'], ['ACTOR', 'AVERAGE_RATINGS', 'CHARACTER', 'DIRECTOR', 'GENRE', 'PLOT', 'RATING', 'REVIEW', 'SONG', 'TITLE', 'TRAILER', 'YEAR']
    elif dataset == "mit-restaurant":
        return ['AMENITY', 'CUISINE', 'DISH', 'HOURS', 'LOCATION', 'PRICE', 'RATING', 'RESTAURANT_NAME'], ['AMENITY', 'CUISINE', 'DISH', 'HOURS', 'LOCATION', 'PRICE', 'RATING', 'RESTAURANT_NAME'], ['AMENITY', 'CUISINE', 'DISH', 'HOURS', 'LOCATION', 'PRICE', 'RATING', 'RESTAURANT_NAME']



def medmentions_type_dict_inv():
    return {'T058': "Health_Care_Activity", "T062": "Research_Activity", "T037": "Injury_or_Poisoning",
            "T038": "Biologic_Function", "T005": "Virus", "T007": "Bacterium", "T204": "Eukaryote",
            "T017": "Anotomical_Structure", "T074": "Medical_Device", "T031": "Body_Substance", "T103": "Chemical",
            "T168": "Food", "T201": "Clinical_Attribute", "T033": "Finding", "T082": "Spatial_Concept",
            "T022": "Body_System", "T091": "Biomedical_Occupation_or_Discipline", "T092": "Organization",
            "T097": "Professional_or_Occupational_Group", "T098": "Population_Group", "T170": "Intellectual_Product",
            "NEG": "NEG"}


def medmentions_type_dict():
    return {v: k for k, v in medmentions_type_dict_inv().items()}


def read_wikipedia(path):
    dump = []
    return open(path, 'r')


def read_results(input_path):
    labels = []
    predictions = []
    with open(input_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            label, prediction = [int(x) for x in line.strip().split('\t')]
            labels.append(label)
            predictions.append(prediction)
    return [labels, predictions]

def read_data_iob(input_path, split, id=False, limit=None):
    with open(input_path+ "/" + split + ".bio.txt", "r") as f:
        lines = f.readlines()
    sentences = []
    labels = []
    sentence = []
    label = []
    tag2id = {"O": 0}
    start_id = 1
    for line in lines:
        if line.strip() == "":
            if sentence:
                sentences.append(sentence)
                labels.append(label)
                sentence = []
                label = []
        else:
            word, tag = line.strip().split()
            sentence.append(word)
            label.append(tag)
            if tag != 'O' and tag not in tag2id:
                tag2id[f"B-{tag.split('-')[1]}"] = start_id
                tag2id[f"I-{tag.split('-')[1]}"] = start_id + 1
                start_id += 2

    if sentence:
        sentences.append(sentence)
        labels.append(label)

    
    content = []
    for tokens, tags in zip(sentences, labels):
        final_sentence = []
        for i in range(len(tokens)):
            token = Token(word=tokens[i], type=tags[i], type_id=tag2id[tags[i]])
            final_sentence.append(token)
        content.append(final_sentence)

    return content 

# tambahan
def read_data_humaid(input_path, split, limit=None):
    """
    Read HUMAID-NER Parquet data and convert character-level
    annotations into BIO-tagged Token objects.
    """

    split_mapping = {
        "train": "train",
        "dev": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test"
    }

    if split not in split_mapping:
        raise ValueError(f"Unknown HUMAID split: {split}")

    parquet_split = split_mapping[split]
    parquet_path = os.path.join(
        input_path,
        f"{parquet_split}.parquet"
    )

    df = pd.read_parquet(parquet_path)

    if limit is not None:
        df = df.head(limit)

    content = []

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
        "NUMBER"
    ]

    tag2id = {"O": 0}

    for entity_type in entity_types:
        tag2id[f"B-{entity_type}"] = len(tag2id)
        tag2id[f"I-{entity_type}"] = len(tag2id)

    for _, row in df.iterrows():
        text = row["text"]
        entities = row["entities"]

        # Create token boundaries using whitespace, punctuation,
        # and entity span boundaries.
        boundaries = {0, len(text)}

        for match in re.finditer(r"\S+", text):
            boundaries.add(match.start())
            boundaries.add(match.end())

        for entity in entities:
            boundaries.add(int(entity["start_char"]))
            boundaries.add(int(entity["end_char"]))

        sorted_boundaries = sorted(boundaries)

        matches = [
            (start, end, text[start:end])
            for start, end in zip(
                sorted_boundaries,
                sorted_boundaries[1:]
            )
            if start < end and not text[start:end].isspace()
        ]

        token_tags = ["O"] * len(matches)

        for entity in entities:
            start = int(entity["start_char"])
            end = int(entity["end_char"])
            entity_type = entity["entity_type"]

            if entity_type not in entity_types:
                raise ValueError(
                    f"Unknown entity type: {entity_type}"
                )

            if start < 0 or end > len(text) or start >= end:
                raise ValueError(
                    f"Invalid entity span: {entity}"
                )

            overlapping_tokens = [
                i
                for i, (token_start, token_end, token_text) in enumerate(matches)
                if token_start < end and token_end > start
            ]

            if not overlapping_tokens:
                raise ValueError(
                    f"Entity does not overlap any token: {entity}"
                )

            for position, token_index in enumerate(overlapping_tokens):
                prefix = "B" if position == 0 else "I"
                new_tag = f"{prefix}-{entity_type}"

                if token_tags[token_index] != "O":
                    raise ValueError(
                        f"Overlapping entity annotations "
                        f"in record {row['record_id']}"
                    )

                token_tags[token_index] = new_tag

        sentence = []

        for (_, _, token_text), tag in zip(matches, token_tags):
            token = Token(
                word=token_text,
                type=tag,
                type_id=tag2id[tag]
            )
            sentence.append(token)

        content.append(sentence)

    return content
# ------------------------------------------------------------------------------------------------------------------

def read_data_medmentions(input_path, split, id=False, limit=None):
    # limit: number of words
    if split == "all":
        data = []
        for split in ["train", "dev", "test"]:
            read_in = os.path.join(input_path, "medmentions." + split + ".ner")
            with open(read_in, "r") as f:
                data += f.readlines()
    else:
        read_in = os.path.join(input_path, "medmentions." + split + ".ner")
        with open(read_in, "r") as f:
            data = f.readlines()[1:-2]  # skipping empty first line
    content = []
    sentence = []
    type_to_id = medmentions_type_dict()
    id_to_type = medmentions_type_dict_inv()
    for l in data[:limit]:
        l = l.strip()
        if not l:
            if sentence:  # sometimes more than one linebreak so make sure that sentence is kept and not empty list
                content.append(sentence)
                sentence = []
            continue
        line = l.split('\t')
        if id:
            token = Token(word=line[0], type=line[1] if line[1] == "O" else line[1].split("-")[0] + '-' + id_to_type[
                line[1].split("-")[1]], type_id=line[1])
        else:
            token = Token(word=line[0], type=line[1],
                          type_id=line[1] if line[1] == "O" else line[1].split("-")[0] + '-' + type_to_id[
                              line[1].split("-")[1]])
        sentence.append(token)
    return content


def read_data_ontonotes(input_path, split, limit=None):
    # limit: number of words
    if "few-shot-paper" in input_path:
        read_in = os.path.join(input_path, split + ".txt")
        with open(read_in, "r") as f:
            data = f.readlines()  # skipping empty first line
        content = []
        sentence = []
        for l in data:
            l = l.strip()
            if not l:
                if sentence:  # sometimes more than one linebreak so make sure that sentence is kept and not empty list
                    content.append(sentence)
                    sentence = []
                continue
            line = l.split(' ')
            token = Token(word=line[0], type=line[1])
            sentence.append(token)
        return content
    else:
        read_in = os.path.join(input_path, "onto." + split + ".ner")
        with open(read_in, "r") as f:
            data = f.readlines()[1:-2]  # skipping empty first line
    content = []
    sentence = []
    for l in data[:limit]:
        l = l.strip()
        if not l:
            if sentence:  # sometimes more than one linebreak so make sure that sentence is kept and not empty list
                content.append(sentence)
                sentence = []
            continue
        line = l.split('\t')
        token = Token(word=line[0], type=line[3], pos=line[1], const=line[2])
        sentence.append(token)
    return content

#
# ini fungsi asli yang di-comment
# def read_entity_descriptions(path):
#     nlp = spacy.load("en_core_web_sm")
#     descriptions = {}
#     with open(path, 'r') as f:
#         lines = f.readlines()
#         for line in lines:
#             content = line.split('\t')
#             print("COntent", content)
#             sent = sent_tokenize(content[1].strip())
#             tokenized = " ".join([' '.join([el.text for el in nlp(sen)]) for sen in sent])
#             descriptions[content[0]] = tokenized
#     return descriptions
# -----------------------------------------------------

# tambahan (diganti dengan ini)
def read_entity_descriptions(path):
    nlp = spacy.load("en_core_web_sm")
    descriptions = {}

    if path.endswith(".json"):
        import json

        with open(path, "r", encoding="utf-8") as f:
            descriptions = json.load(f)

    else:
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()

            for line in lines:
                content = line.strip().split('\t', 1)

                if len(content) != 2:
                    continue

                descriptions[content[0]] = content[1]

    tokenized_descriptions = {}

    for entity_type, description in descriptions.items():
        sent = sent_tokenize(description)

        tokenized = " ".join(
            [
                " ".join([el.text for el in nlp(sentence)])
                for sentence in sent
            ]
        )

        tokenized_descriptions[entity_type] = tokenized

    return tokenized_descriptions
