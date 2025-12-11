#! /bin/bash
  
TIMESTAMP=$(date +'%Y.%m.%d-%H:%M:%S')

NET_DEVICE="enp86s0f1"
MLP_GPU=8
MLP_MPI_HOSTFILE=$2
MLP_WORKER_0_PORT=29500
MLP_WORKER_NUM=$3

source $1

mkdir -p logs/${EXP_NAME}

mpirun -np $((MLP_WORKER_NUM * MLP_GPU)) \
        --hostfile ${MLP_MPI_HOSTFILE} \
        --allow-run-as-root   \
        --output-filename logs/${TIMESTAMP} \
        --mca oob_tcp_if_include enp86s0f1 \
        -x NCCL_IB_TC=106 \
        -x NCCL_IB_GID_INDEX=1 \
        -x NCCL_DEBUG=warn \
        -x PATH \
        -x MASTER_ADDR=$(cat $MLP_MPI_HOSTFILE | head -n 1 | sed -s 's/slots=8//g') \
        -x MASTER_PORT=${MLP_WORKER_0_PORT} \
        -x GLOO_SOCKET_IFNAME=${NET_DEVICE} \
        -x NCCL_SOCKET_IFNAME=${NET_DEVICE} \
        -x CUDA_DEVICE_MAX_CONNECTIONS=1 \
        -x NCCL_IB_HCA=roce01,roce11,roce21,roce31,roce41,roce51,roce61,roce71,roce00,roce10,roce20,roce30,roce40,roce50,roce60,roce70 \
	-x LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/workspace/infrawaves/share/nccl/build/lib/ \
	-x NCCL_P2P_USE_CUDA_MEMCPY=0 \
	-x NCCL_DEBUG_SUBSYS=p2p \
	python   ${script_path} ${gpt_options}    2>&1 | tee logs/${EXP_NAME}/output_${TIMESTAMP}.log


#-x NCCL_DEBUG=INFO -x NCCL_IB_HCA=roce -x NCCL_PXN_DISABLE=1 -x NCCL_IB_GID_INDEX=1 -x NCCL_SOCKET_IFNAME=enp86s0f1  -x NCCL_MAX_NCHANNELS=1  -x UCX_NET_DEVICES=enp86s0f1 -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/workspace/infrawaves/share/nccl/build/lib/ -x NCCL_P2P_USE_CUDA_MEMCPY=1 -x NCCL_PROTO=Simple -x NCCL_IB_MERGE_NICS=0       -x NCCL_DEBUG= -x NCCL_DEBUG_SUBSYS=p2p  -x NCCL_BUFFSIZE=33554432 \
