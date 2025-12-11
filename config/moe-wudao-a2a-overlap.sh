#!/bin/bash
EXP_NAME="moe"
script_path="pretrain_gpt.py"
gpt_options="
    --bf16 \
    --no-overlap-p2p-communication \
    --num-layers 32 \
    --hidden-size 4096 \
    --ffn-hidden-size 14336 \
    --seq-length 4096 \
    --group-query-attention \
    --num-query-groups 8 \
    --max-position-embeddings 32768 \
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
    --rotary-base 1000000 \
    --no-masked-softmax-fusion \
    --manual-gc \
    --micro-batch-size 1 \
    --global-batch-size $((64 * PET_NNODES)) \
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 4 \
    --use-distributed-optimizer \
    --recompute-granularity selective \
    --num-layers-per-virtual-pipeline-stage 2 \
    --sequence-parallel \
    --optimizer adam \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --lr 1e-4 \
    --min-lr 1.0e-5 \
    --lr-decay-style cosine \
    --train-iters 15 \
    --lr-decay-iters 9000 \
    --lr-warmup-fraction .01 \
    --clip-grad 1.0 \
    --weight-decay 1e-2 \
    --hidden-dropout 0.0 \
    --attention-dropout 0.0 \
    --initial-loss-scale 65536 \
    --data-path ./moe/wudao_mistralbpe_content_document \
    --tokenizer-type Llama2Tokenizer \
    --tokenizer-model ./moe/tokenizer.model \
    --split 949,50,1 \
    --log-interval 1 \
    --eval-iters 20 \
    --eval-interval 1000 \
    --save-interval 2500 \
    --log-throughput \
    --timing-log-level 0 \
    --log-timers-to-tensorboard \
    --log-memory-to-tensorboard \
    --distributed-timeout-minutes 60 \
    --init-method-std 0.01 \
    --moe-token-dispatcher-type alltoall \
    --expert-model-parallel-size 8 \
    --num-experts 8 \
    --moe-router-topk 2 \
    --moe-router-dtype=fp32 \
    --moe-router-load-balancing-type aux_loss \
    --moe-aux-loss-coeff 1e-2 \
    --overlap-param-gather \
    --overlap-grad-reduce \
    --overlap-moe-expert-parallel-comm \
"
    # --batch-p2p-communication \
    # --account-for-embedding-in-pipeline-split \
    # --account-for-loss-in-pipeline-split \
    # DATA_PATH=./moe/wudao_mistralbpe_content_document