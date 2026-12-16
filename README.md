# OpenBioNER: Lightweight Open-Domain Biomedical Named Entity Recognition Through Entity Type Descriptions

**OpenBioNER** is a BERT-based model designed for open-domain Biomedical Named Entity Recognition (BioNER). By using **natural language descriptions** of target entity types, OpenBioNER can identify any biomedical entity type without retraining, making it a flexible solution for handling new, unseen entities.

This model is pretrained on high-quality synthetic "silver" annotations, generated through **self-supervision by Large Language Models (LLMs)**, optimizing it for zero-shot performance and adaptability in evolving biomedical contexts.

# Inference Time Cost
We compare the inference time of OpenBioNER and GLiNER on both CPU and GPU (Tesla T4) using a [Google Colab notebook](https://colab.research.google.com/drive/1CFokrWlijiACPgYIMk2qD5PJIib7zfph?usp=sharing) for easy replication.

OpenBioNER is seamlessly integrated into the [IBM Zshot library](https://github.com/IBM/zshot), which also supports GLiNER. This integration allows for straightforward evaluation and comparison of the two models.
