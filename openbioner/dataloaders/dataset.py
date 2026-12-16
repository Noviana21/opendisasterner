import spacy

# tambahan
import pandas as pd 
# -------------------------------------

from torch.utils.data import Dataset
import glob
import gzip
import json
import random
random.seed(42)
from openbioner.utils.utils import convert_json_to_bio


class WikiDataWikiPediaReader(Dataset):
    def __init__(self,
                 labeled_sentences_files,
                 entity_class_description_file=None,
                 label_dictionary=None,
                 entity_id='wikipedia_id',
                 max_valid_size=5000
                 ):
        """
        Load dataset from wikipedia-wikidata
        :param labeled_sentences_files: path to labeled sentences files
        :param entity_class_description_file: path to entity class file
        :param label_dictionary: a map from entities to label_ids and descriptions
        """
        if label_dictionary is not None:
            self.label_dictionary = label_dictionary
        else:
            wpd = WikiPediaDescription(entity_class_description_file)
            self.label_dictionary = wpd.label_dictionary

        self.data = []
        self.files = glob.glob(labeled_sentences_files.replace("\\", ""))
        self.files.sort()
        self.nlp = spacy.load("en_core_web_sm")

        print("Number of input file:", len(self.files))

        for fname in self.files:
            print("Reading data from file", fname)
            if fname.endswith('.gz'):
                with gzip.open(fname, 'rt') as f:
                    data = json.load(f)
            else:
                with open(fname, "rt") as f:
                    data = json.load(f)
            print("Overall data size", len(data))
            new_data = []
            for d in data:
                entities = []
                for e in d['entities']:
                    if e[entity_id] and e[entity_id] in self.label_dictionary:
                        entities.append({"label_id": e[entity_id],
                                         "span-offset": e["span-offset"]
                                         })
                if len(entities) > 0:
                    d['entities'] = entities
                    new_data.append(d)
            data = new_data

            self.data += data
        if len(self.data) > max_valid_size:
            self.data = self.data[:max_valid_size]
        print("Number of labels", len(self.label_dictionary), "Data size", len(self.data))

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)

    def convert_to_bio(self):
        data = [convert_json_to_bio(x, self.nlp, self.label_dictionary) for x in self.data]
        return data

# tambahan
class HUMAIDNERReader(Dataset):
    def __init__(self, data_file):
        self.data = pd.read_parquet(data_file).to_dict("records")

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)
# ------------------------------------------------------------------

class WikiPediaDescription:
    def __init__(self, entity_class_description_file):
        """
        Load wikidata-wikipedia descriptions from description file
        :param entity_class_description_file:
        """
        self.label_dictionary = {}
        if entity_class_description_file is not None:
            if entity_class_description_file.endswith('.gz'):
                with gzip.open(entity_class_description_file, 'rb') as f:
                    lines = f.readlines()
                    entity_class_description = []
                    for line in lines:
                        entity_class_description.append(json.loads(line))
            else:
                with open(entity_class_description_file, "rt") as f:
                    lines = f.readlines()
                    entity_class_description = []
                    for line in lines:
                        entity_class_description.append(json.loads(line))
            for ed in entity_class_description:
                idx = ed['idx']
                description = ed['text']
                title = ed['title']
                self.label_dictionary[idx] = {'id': len(self.label_dictionary),
                                              'description': description,
                                              'title': title}
            print("The number of classes:", len(self.label_dictionary))

    def split(self, split_ratio=0.9):
        train_wd = WikiPediaDescription(None)
        test_wd = WikiPediaDescription(None)
        n = int(len(self.label_dictionary)*split_ratio)
        idx = list(self.label_dictionary.keys())
        random.shuffle(idx)
        for i in range(len(self.label_dictionary)):
            if i < n:
                train_wd.label_dictionary[idx[i]] = self.label_dictionary[idx[i]]
            else:
                test_wd.label_dictionary[idx[i]] = self.label_dictionary[idx[i]]
        print("Split the class description into two parts with size", len(train_wd.label_dictionary), len(test_wd.label_dictionary))
        return train_wd, test_wd

    def class_sampling(self, min_classes, max_classes):
        """
        random sampling of classes
        :param min_classes: min number of classes
        :param max_classes: max number of classes
        :return:
        """
        num_classes = random.randint(min_classes, max_classes)
        random_choices = [(k,v) for k, v in self.label_dictionary.items()]
        random_choices = random.choices(random_choices, k=num_classes)
        sampled_label_dictionary = {}
        for k,v in random_choices:
            v['idx'] = len(sampled_label_dictionary)
            sampled_label_dictionary[k] = v
        train_labels = {}
        for k, v in sampled_label_dictionary.items():
            train_labels[k] = v
        return train_labels

