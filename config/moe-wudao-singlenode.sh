#sd !/bin/bash
EXP_NAME="moe-singlenode"
script_path="pretrain_gpt.py"

MODEL_ARGS="
    --use-mcore-models
    --disable-bias-linear
    --seq-length 4096
    --max-position-embeddings 32768
    --num-layers 32
    --hidden-size 2560
    --ffn-hidden-size 6912
    --num-attention-heads 32
    --init-method-std 0.01
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --normalization RMSNorm
    --position-embedding-type rope
    --swiglu
    --untie-embeddings-and-output-weights
    --group-query-attention
    --num-query-groups 8
    --no-masked-softmax-fusion
    --no-position-embedding
    --rotary-base 1000000
"

MOE_ARGS="
    --num-experts 8
    --moe-router-topk 2
    --moe-router-load-balancing-type aux_loss
    --moe-aux-loss-coeff 1e-2
    --moe-token-dispatcher-type alltoall
    --moe-grouped-gemm
    --overlap-param-gather
    --overlap-grad-reduce
    --overlap-moe-expert-parallel-comm
"
# --overlap-param-gather
#     --overlap-grad-reduce
#     --overlap-moe-expert-parallel-comm
# --delay-wgrad-compute


DATA_ARGS="
    --tokenizer-type Llama2Tokenizer \
    --tokenizer-model ./moe/tokenizer.model \
    --data-path ./moe/wudao_mistralbpe_content_document \
    --split 949,50,1 \
"

TRAINING_ARGS="
    --micro-batch-size 1 \
    --global-batch-size 16 \
    --lr 1e-4 \
    --train-iters 2 \
    --lr-decay-iters 320000 \
    --lr-decay-style cosine \
    --min-lr 1.0e-5 \
    --weight-decay 0.1 \
    --lr-warmup-iters 500 \
    --clip-grad 1.0 \
    --bf16 \
"

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size 1 \
    --pipeline-model-parallel-size 4 \
    --expert-model-parallel-size 2 \
    --use-distributed-optimizer \
    --mtp-num-layers 1 \
    --num-layers-per-virtual-pipeline-stage 2 \
    --sequence-parallel \
"
LOGGING_ARGS="
    --log-interval 1 \
    --eval-iters 20000 \
    --eval-interval 10000 \
    --save-interval 10000 \
    --no-load-optim \
    --no-load-rng \
    --log-throughput \
    --timing-log-level 0 \
"
    # --distributed-timeout-minutes 60 \

gpt_options="
    ${MODEL_ARGS} \
    ${MODEL_PARALLEL_ARGS} \
    ${TRAIN_ARGS} \
    ${MOE_ARGS} \
    ${DATA_ARGS} \
    ${TRAINING_ARGS} \
    ${LOGGING_ARGS} \
"
