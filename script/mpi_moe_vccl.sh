#! /bin/bash

TIMESTAMP=$(date +'%Y.%m.%d-%H:%M:%S')

NET_DEVICE="bond0"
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
        --mca oob_tcp_if_include ${NET_DEVICE} \
        -x NCCL_DEBUG=verdsion \
        -x MASTER_ADDR=$(cat $MLP_MPI_HOSTFILE | head -n 1 | sed -s 's/slots=8//g') \
        -x MASTER_PORT=${MLP_WORKER_0_PORT} \
        -x GLOO_SOCKET_IFNAME=${NET_DEVICE} \
        -x NCCL_SOCKET_IFNAME=${NET_DEVICE} \
        -x LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvshmem/12:$LD_LIBRARY_PATH \
        -x NCCL_IB_HCA="mlx5_0:1,mlx5_1:1,mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1" \
        -x LD_PRELOAD=/inspire/hdd/global_user/huxiaohe-p-huxiaohe/liuda/vccl_2.26.6-1/build/lib/libnccl.so \
        -x NCCL_PASS_SM=1 \
        -x NCCL_PXN_DISABLE=1 \
        -x NCCL_PSM_FORCE_ZEROCOPY=1 \
        -x NCCL_IB_GID_INDEX=3 \
        -x NCCL_NVLS_ENABLE=0 \
        -x CUDA_DEVICE_MAX_CONNECTIONS=1 \
        -x NCCL_ENABLE_FAULT_TOLERANCE=0 \
	python  ${script_path} ${gpt_options}    2>&1 | tee logs/${EXP_NAME}/output_${TIMESTAMP}.log
        # ./script/nsys.sh python ${script_path} ${gpt_options}
        # -x NCCL_DEBUG_SUBSYS=P2P \
        # -x NCCL_NET_PLUGIN=/inspire/hdd/global_user/huxiaohe-p-huxiaohe/libnccl-net.so.1 \
        # -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/inspire/hdd/global_user/huxiaohe-p-huxiaohe/liuda/vccl_clean/build/lib \
        # bash -c "echo [\$(hostname)] rank=\${OMPI_COMM_WORLD_RANK}; python ${script_path} ${gpt_options}"
        # -x NCCL_SHM_DISABLE=1 \
        # -x NCCL_P2P_DISABLE=1 \
        # -x NCCL_IB_HCA=mlx5_00,mlx5_10,mlx5_20,mlx5_30,mlx5_40,mlx5_50,mlx5_60,mlx5_70 \
        # export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu/nvshmem/12:$LD_LIBRARY_PATH
