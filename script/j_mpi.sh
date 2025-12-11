#! /bin/bash
  
TIMESTAMP=$(date +'%Y.%m.%d-%H:%M:%S')

NET_DEVICE="enp86s0f0"
MLP_GPU=8
MLP_MPI_HOSTFILE=host-1
MLP_WORKER_0_PORT=29500
MLP_WORKER_NUM=1

source $1

mkdir -p logs/${EXP_NAME}

mpirun -np $((MLP_WORKER_NUM * MLP_GPU)) \
        --hostfile ${MLP_MPI_HOSTFILE} \
        --allow-run-as-root   \
        --output-filename logs/${TIMESTAMP} \
        --mca oob_tcp_if_include enp86s0f0 \
        -x NCCL_IB_TC=106 \
        -x NCCL_IB_GID_INDEX=1 \
	-x NCCL_NVLS_ENABLE=0 \
        -x NCCL_DEBUG=version \
	-x PROFILER_LOG_PATH=./logs/log_profiler/ \
        -x PATH \
        -x MASTER_ADDR=$(cat $MLP_MPI_HOSTFILE | head -n 1 | sed -s 's/slots=8//g') \
        -x MASTER_PORT=${MLP_WORKER_0_PORT} \
        -x GLOO_SOCKET_IFNAME=${NET_DEVICE} \
        -x NCCL_SOCKET_IFNAME=${NET_DEVICE} \
        -x CUDA_DEVICE_MAX_CONNECTIONS=1 \
	python   ${script_path} ${gpt_options}    2>&1 | tee logs/${EXP_NAME}/output_${TIMESTAMP}.log

