#!/bin/bash

for dataset in JNLPBA AnatEM
do
  for max_samples in 500 1000 -1
  do
    # Set batch size conditionally
    if [ "$dataset" = "JNLPBA" ]; then
      batch_size=32
    else
      batch_size=64
    fi
    echo "Running with dataset=$dataset and max_samples=$max_samples and batch_size=$batch_size"
    
    python3 -u -m openbioner.train \
      --input_path /unibo/juicener/Dataset/$dataset \
      --lr 2e-5 \
      --batch $batch_size \
      --mask_probability 0.5 \
      --entity_description_path /unibo/juicener/out/descriptions \
      --checkpoint xencoder/checkpoint/${dataset}_smxm_$max_samples \
      --mode tagger_multiclass_filtered_classes \
      --dataset $dataset \
      --epochs 20 \
      --setting supervised \
      --max_samples $max_samples \
      --model_id dmis-lab/biobert-base-cased-v1.1
  done
done

