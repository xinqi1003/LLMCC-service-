#! /bin/bash

TIMESTAMP=$(date +'%Y.%m.%d-%H:%M:%S')

NET_DEVICE="bond4"
MLP_GPU=8
MLP_MPI_HOSTFILE=$2
MLP_WORKER_0_PORT=29500
MLP_WORKER_NUM=$3
LOG=tensorboard/
source $1

mkdir -p logs/${EXP_NAME}
mkdir -p /workspace/infrawaves/Train/logs/j_NT_${TIMESTAMP}
mpirun -np $((MLP_WORKER_NUM * MLP_GPU)) \
        --hostfile ${MLP_MPI_HOSTFILE} \
        --allow-run-as-root   \
	-mca routed_radix 600 -mca plm_rsh_no_tree_spawn 1 \
	--mca oob_tcp_if_include ${NET_DEVICE} \
	--mca btl_tcp_if_include ${NET_DEVICE} \
	--output-filename logs/${TIMESTAMP} \
        -x NCCL_DEBUG=VERSION \
        -x PATH \
	-x LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/workspace/infrawaves/Train/vccl_2.21.51x/build/lib \
	-x NCCL_TELEMETRY_ENABLE=0 \
	-x NCCL_TELEMETRY_LOG_PATH=/workspace/infrawaves/Train/logs/j_NT_${TIMESTAMP}/ \
        -x MASTER_ADDR=$(cat $MLP_MPI_HOSTFILE | head -n 1 | sed -s 's/slots=8//g') \
        -x MASTER_PORT=${MLP_WORKER_0_PORT} \
        -x GLOO_SOCKET_IFNAME=${NET_DEVICE} \
        -x NCCL_SOCKET_IFNAME=${NET_DEVICE} \
	-x NCCL_IB_RETRY_CNT=255 \
	-x NCCL_IB_TIMEOUT=25 \
	-x CUDA_DEVICE_MAX_CONNECTIONS=1 \
	-x NCCL_NVLS_ENABLE=0 \
	-x LD_PRELOAD=/workspace/infrawaves/Train/cudaevent_intercept/watchdog-2.so \
        python   ${script_path} ${gpt_options}    2>&1 | tee logs/${EXP_NAME}/output_${TIMESTAMP}.log
