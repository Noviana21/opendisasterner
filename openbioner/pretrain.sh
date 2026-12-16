python3 -u -m openbioner.pretrain \
  --model_id dmis-lab/biobert-base-cased-v1.1 \
  --batch 8 \
  --log_filename out_pretrain_pile_ner_pubmed.log \
  --extracted_labels_filename extracted_labels_pile_ner_pubmed.txt \
  --checkpoint base_pile_ner_pubmed \
  --mode tagger_multiclass_filtered_classes \
  --num_dev_labels 0 \
  --min_sample_class 15 \
  --max_sample_class 25 \
  --lr 2e-5 \
  --input_path /unibo/juicener/filtered_data.csv \
  --category_path /unibo/juicener/data/cat_index_filtered.json \
  --description_path /unibo/juicener/data/descriptions_dict_DEF.json \
  --dataset pubmed \
  --epochs 1 
    
