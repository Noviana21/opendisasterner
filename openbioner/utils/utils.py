import torch
import random
import ast
import json
import pandas as pd
# tambahan
import spacy
# ------------------------------------- 

from transformers import TensorType
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
from openbioner.utils.wrappers import Token


class RequiredParam(object):
    @staticmethod
    def check(argdict, caller=None):
        for k, v in argdict.items():
            if v is RequiredParam:
                raise Exception(f''''{k:s}' is a required parameter but not provided for '{caller:s}'.''')


def prepare_data(texts, tokenizer, max_length):
    input_encodings = tokenizer.batch_encode_plus(texts,
                                                  padding=True,
                                                  truncation=True if max_length is not None else False,
                                                  max_length=max_length,
                                                  return_attention_mask=True,
                                                  return_tensors=TensorType.PYTORCH)
    return input_encodings


def get_entity_index(token_offset, entity_offset):
    mask_entity = [-1]*len(token_offset)
    j = 0
    for x, y in entity_offset:
        i = 0
        for s, e in token_offset:
            if x < y and s >= x and e <= y:
                mask_entity[i] = j
            i += 1
        j += 1
    return torch.tensor(mask_entity).unsqueeze(0).to(device)


def get_entity_indices(input_encodings, entity_offsets):
    entity_indices = []
    for i in range(len(entity_offsets)):
        token_offset = input_encodings.encodings[i].offsets
        entity_offset = entity_offsets[i]
        ei = get_entity_index(token_offset, entity_offset)
        entity_indices.append(ei)
    entity_indices = torch.cat(entity_indices)
    return entity_indices.to(device)


def get_entity_embeddings(hidden_states, entity_indices, directions):
    entity_embeddings = []
    for i in range(len(entity_indices)):
        entity_index = entity_indices[i]
        entity_embedding = []
        for j in range(2):
            mask_entity_index = entity_index == j
            entity_token_embeddings = hidden_states[i][mask_entity_index]
            entity_embedding.append(torch.mean(entity_token_embeddings, dim=0))
        if directions is None or directions[i] == 0:
            entity_embedding = torch.cat(entity_embedding)
        else:
            entity_embedding.reverse()
            entity_embedding = torch.cat( entity_embedding)
        entity_embeddings.append(entity_embedding.unsqueeze(0))
    return torch.cat(entity_embeddings).to(device)


def convert_json_to_bio(x, spacy_nlp, labels):
    doc = spacy_nlp(x['text'])
    sentence = []
    prev_entity_idx = None
    for t in doc:
        idx = t.idx
        text = t.text
        label, entity_idx = get_label_from_offset(idx, x['entities'], labels)
        if label is None:
            token = Token(word=text, type='O')
        else:
            if prev_entity_idx is None:
                token = Token(word=text, type='B-'+label)
            else:
                token = Token(word=text, type='I-'+label)
        sentence.append(token)
        prev_entity_idx = entity_idx
    return sentence

# tambahan
def convert_humaid_to_bio(x, spacy_nlp, label2id):
    doc = spacy_nlp(x['text'])
    sentence = []

    entities = sorted(
        x['entities'],
        key=lambda e: e['start_char']
    )

    for token in doc:
        token_start = token.idx
        token_end = token.idx + len(token.text)

        matched_entity = None

        for entity in entities:
            entity_start = entity['start_char']
            entity_end = entity['end_char']

            if token_start >= entity_start and token_end <= entity_end:
                matched_entity = entity
                break

        if matched_entity is None:
            sentence.append(
                Token(word=token.text, type='O', type_id=0)
            )
        else:
            label = matched_entity['entity_type']

            # Tentukan B atau I berdasarkan posisi token
            if token_start == matched_entity['start_char']:
                bio_label = 'B-' + label
            else:
                bio_label = 'I-' + label

            sentence.append(
                Token(
                    word=token.text,
                    type=bio_label,
                    type_id=label2id[label]
                )
            )

    return sentence
# ------------------------------------------------------

# tambahan
def read_data_humaid(file_path, nlp, label2id):
    df = pd.read_parquet(file_path)

    data = []

    for _, row in df.iterrows():
        sentence = convert_humaid_to_bio(
            row.to_dict(),
            nlp,
            label2id
        )
        data.append(sentence)

    print("Number of HUMAID-NER data:", len(data))

    return data
# -----------------------------------------------------------

# tambahan
def get_train_types_humaid(data, dev_labels_selected=[]):
    flattened_data = [item for sublist in data for item in sublist]

    train_count = pd.DataFrame(
        [
            item.type[2:]
            for item in flattened_data
            if item.type_id > 0
        ]
    ).value_counts()

    categories = [
        item[0]
        for item in train_count.index.to_list()
    ]

    train_types = [
        label
        for label in categories
        if label not in dev_labels_selected
    ]

    return train_types
# -------------------------------------------------------

def get_label_from_offset(idx, entities, labels):
    label = None
    entity_idx = None
    i = 0
    for entity in entities:
        if entity['span-offset'][0] <= idx < entity['span-offset'][1]:
            label = labels[entity['label_id']]['title']
            entity_idx = i
            break
        i += 1
    return label, entity_idx


def get_entity_descriptions_negative(labels):
    entities = ['NEG']
    descriptions = ['neg']
    for label in labels.values():
        entities.append(label['title'])
        descriptions.append(label['description'])
    return entities, descriptions


##############################################################################
#                      FUNCTIONS FOR PUBMED DATA                             #
##############################################################################

def read_data_pubmed(file_path, categories):

    if file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
        # Convert the string representation of the list to an actual list
        df['tokens'] = df['tokens'].apply(ast.literal_eval)
        df['ner_tags'] = df['ner_tags'].apply(ast.literal_eval)
        print(df.ner_tags)
        categories['NEG'] = 0
        data = []
        for _, row in df.iterrows():
            tokens = row.tokens
            tags = row.ner_tags
            tuples = [(tokens[i],tags[i]) for i in range(len(tokens))]
            items = [Token(word=token, type=tag, type_id=categories[tag] if tag != 'O' else categories['NEG']) for token, tag in tuples]
            data.append(items)
        for sentence in data[:1]:
            for tok in sentence:
                print(tok.type_id)
        return data

    return None


def get_data_spilts_pubmed(file_path, swapped_categories):
    
    data = read_data_pubmed(file_path, swapped_categories)

    train_size = int(len(data) * 0.8)
    train_data = data[:train_size]
    dev_data = data[train_size:]

    print("Number of Train data:", len(train_data))
    print("Number of Dev data:", len(dev_data))

    return train_data, dev_data


def get_train_types_pubmed(data, swapped_categories, dev_labels_selected=[]):
    flattened_data = [item for sublist in data for item in sublist]
    train_count = pd.DataFrame([item.type[2:] for item in flattened_data if item.type_id > 0]).value_counts()
    
    categories = [item[0] for item in train_count.index.to_list()]
    # select as train label if the label is not already in validation labels 
    train_types = [lbl for lbl in categories if lbl not in dev_labels_selected]

    return train_types


def get_dev_labels_and_descriptions_pubmed(data, entity_descriptions_splits, swapped_categories, description_dict, num_labels = 50):
    
    flattened_data = [item for sublist in data for item in sublist]
    
    # Just consider the top 100 frequent label in validation set to establish the ones used during model evaluation
    dev_count = pd.DataFrame([swapped_categories[item.type][2:] for item in flattened_data if item.type_id > 0]).value_counts()[:num_labels*2]
    dev_frequent_labels = [item[0] for item in dev_count.index.to_list()]

    # select labels at even position index from the 100 most frequent. They will be used as actual validation label
    dev_labels_selected = dev_frequent_labels[::2]
    entity_descriptions_splits['dev']['labels'].extend( dev_labels_selected )

    descs = [description_dict[label] for label in dev_labels_selected]
    entity_descriptions_splits['dev']['descriptions'].extend( descs )

    return entity_descriptions_splits

def get_train_labels_and_descriptions_pubmed( train_types, entity_descriptions_splits, description_dict,  sampling=False, min_sample_class=-1, max_sample_class=-1):
    
    if sampling and len(train_types) > 25:
        # Ensure max_sample_class does not exceed the number of available types
        effective_max_sample_class = min(max_sample_class, len(train_types))
        num_classes = random.randint(min_sample_class, effective_max_sample_class)
        print("NUM CLASSES EXTRACTED:", num_classes)
        train_labels_selected = random.sample(train_types, num_classes)
    else: 
        train_labels_selected = train_types
    #entity_descriptions_splits['train']['labels'] = entity_descriptions_splits['train']['labels'][:1]
    entity_descriptions_splits['train']['labels'].extend( train_labels_selected )
    #print(entity_descriptions_splits['train']['labels'])
    #entity_descriptions_splits['train']['descriptions'] = entity_descriptions_splits['train']['descriptions'][:1]
    descs = [description_dict[label] for label in train_labels_selected]
    entity_descriptions_splits['train']['descriptions'].extend( descs )

    return entity_descriptions_splits

def get_negative_description():
    return """Coal, water, oil, etc. are normally used for traditional electricity generation. However using liquefied natural gas as fuel for joint circulatory electircity generation has advantages. The chief financial officer is the only one there taking the fall. It has a very talented team, eh. What will happen to the wildlife? I just tell them, you've got to change. They're here to stay. They have no insurance on their cars. What else would you like? Whether holding an international cultural event or setting the city's cultural policies, she always asks for the participation or input of other cities and counties."""


def create_entity_descriptions_splits_pubmed(split):
    return {split: {'labels': ['NEG'], 'descriptions': [get_negative_description()]}}

def get_categories(file_path):
    with open(file_path) as f:
        categories = json.load(f)
    return categories

def get_swapped_categories(categories):
    swapped_categories = {v: k for k, v in categories.items()}
    return swapped_categories

def get_descriptions(file_path):
    with open(file_path, "r") as file:
        descriptions= json.load(file)
        descriptions['O'] = ''
    return descriptions


