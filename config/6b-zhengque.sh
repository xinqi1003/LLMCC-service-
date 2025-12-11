#!/bin/bash
VOCAB_FILE=./train-data/data/gpt2-vocab.json
MERGE_FILE=./train-data/data/gpt2-merges.txt
DATA_PATH=./train-data/data/CodeData-gpt2_text_document
EXP_NAME="6b"
# MICRO_BATCH_SIZE=4
GLOBAL_BATCH_SIZE=$((MLP_WORKER_NUM * 128))
# TP_SIZE=2
# PP_SIZE=2
NHIDDEN=4096
FFN_HIDDEN=14336
NLAYERS=32
NHEADS=32
SEQ_LEN=4096
SAVE_INTERVAL=10000
script_path="pretrain_gpt.py"
# OPTIMIZER_ARGS="
#  --optimizer adam \
#  --adam-beta1 0.9 \
#  --adam-beta2 0.95 \
#  --adam-eps 1e-8 \
#  --lr 1.5e-4 \
#  --min-lr 1.0e-5 \
#  --lr-decay-style cosine \
#  --train-iters 100000 \
#  --lr-decay-iters 9000 \
#  --lr-warmup-fraction .01 \
#  --clip-grad 1.0 \
#  --weight-decay 1e-2 \
#  --hidden-dropout 0.0 \
#  --attention-dropout 0.0 \
#  --initial-loss-scale 65536 \
# "
# MODEL_ARGS="
#  --bf16 \
#  --num-layers $NLAYERS \
#  --hidden-size $NHIDDEN \
#  --ffn-hidden-size $FFN_HIDDEN \
#  --seq-length $SEQ_LEN \
#  --tokenizer-type GPT2BPETokenizer \
#  --group-query-attention \
#  --num-query-groups 2 \
#  --max-position-embeddings $SEQ_LEN \
#  --num-attention-heads $NHEADS \
#  --disable-bias-linear \
#  --swiglu \
#  --use-flash-attn \
#  --transformer-impl transformer_engine \
#  --untie-embeddings-and-output-weights \
#  --position-embedding-type rope \
#  --no-position-embedding \
#  --normalization RMSNorm \
#  --use-mcore-models \
#  --manual-gc \
# "
# TRAINING_ARGS="
#  --no-check-for-nan-in-loss-and-grad \
#  --micro-batch-size $MICRO_BATCH_SIZE \
#  --global-batch-size $GLOBAL_BATCH_SIZE \
#  --tensor-model-parallel-size $TP_SIZE \
#  --pipeline-model-parallel-size $PP_SIZE \
#  --use-distributed-optimizer \
#  --recompute-granularity selective \
#  --sequence-parallel \
#  --batch-p2p-communication \
#  --num-layers-per-virtual-pipeline-stage 2 \
# "
# DATA_ARGS="
#  --data-path $DATA_PATH \
#  --vocab-file $VOCAB_FILE \
#  --merge-file $MERGE_FILE \
#  --split 949,50,1 \
# "
# OUTPUT_ARGS="
#  --log-interval 1 \
#  --eval-iters 4 \
#  --eval-interval 10000 \
#  --save-interval $SAVE_INTERVAL \
#  --log-throughput \
#  --timing-log-level 0 \
#  --log-timers-to-tensorboard \
#  --log-memory-to-tensorboard \
#  --seed 1024 \
# "
gpt_options="
 --bf16 \
  --num-layers 31 \
  --hidden-size 4096 \
  --ffn-hidden-size 14336 \
  --seq-length 4096 \
  --tokenizer-type GPT2BPETokenizer \
  --group-query-attention \
  --num-query-groups 2 \
  --max-position-embeddings 4096 \
  --num-attention-heads 32 \
  --disable-bias-linear \
  --swiglu \
  --use-flash-attn \
  --transformer-impl transformer_engine \
  --untie-embeddings-and-output-weights \
  --position-embedding-type rope \
  --no-position-embedding \
  --normalization RMSNorm \
  --use-mcore-models \
  --manual-gc \
  --micro-batch-size 4 \
  --global-batch-size $GLOBAL_BATCH_SIZE \
  --tensor-model-parallel-size 2 \
  --pipeline-model-parallel-size 2 \
  --use-distributed-optimizer \
  --recompute-granularity selective \
  --num-layers-per-virtual-pipeline-stage 4 \
  --batch-p2p-communication \
  --sequence-parallel \
  --optimizer adam \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --adam-eps 1e-8 \
  --lr 1.5e-4 \
  --min-lr 1.0e-5 \
  --lr-decay-style cosine \
  --train-iters 10000 \
  --lr-decay-iters 9000 \
  --lr-warmup-fraction .01 \
  --clip-grad 1.0 \
  --weight-decay 1e-2 \
  --hidden-dropout 0.0 \
  --attention-dropout 0.0 \
  --initial-loss-scale 65536 \
  --data-path ./train-data/data/CodeData-gpt2_text_document \
  --vocab-file ./train-data/data/gpt2-vocab.json \
  --merge-file ./train-data/data/gpt2-merges.txt \
  --split 949,50,1 \
  --log-interval 1 \
  --eval-iters 10 \
  --eval-interval 1000 \
  --save-interval 2500 \
  --log-throughput \
  --timing-log-level 0 \
  --log-timers-to-tensorboard \
  --log-memory-to-tensorboard \
  --distributed-timeout-minutes 60 \
  --init-method-std 0.01 \
  --account-for-embedding-in-pipeline-split \
"