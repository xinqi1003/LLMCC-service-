#!/bin/bash
# Use $PMI_RANK for MPICH and $SLURM_PROCID with srun.
if [ $OMPI_COMM_WORLD_RANK -eq 0 ]; then
  nsys profile --force-overwrite true --duration 60 -t cuda,nvtx,osrt --kill none -o vccl_a2a_moe_rank${OMPI_COMM_WORLD_RANK} -e NSYS_MPI_STORE_TEAMS_PER_RANK=1 "$@"
else
  "$@"
fi
# if [ $OMPI_COMM_WORLD_RANK -eq 0 ] || [ $OMPI_COMM_WORLD_RANK -eq 8 ] || [ $OMPI_COMM_WORLD_RANK -eq 16 ] || [ $OMPI_COMM_WORLD_RANK -eq 24 ] || [ $OMPI_COMM_WORLD_RANK -eq 32 ] || [ $OMPI_COMM_WORLD_RANK -eq 40 ] || [ $OMPI_COMM_WORLD_RANK -eq 48 ] || [ $OMPI_COMM_WORLD_RANK -eq 56 ]; then
# if [ $OMPI_COMM_WORLD_RANK -eq 0 ] || [ $OMPI_COMM_WORLD_RANK -eq 1 ] || [ $OMPI_COMM_WORLD_RANK -eq 2 ] || [ $OMPI_COMM_WORLD_RANK -eq 3 ] || [ $OMPI_COMM_WORLD_RANK -eq 4 ] || [ $OMPI_COMM_WORLD_RANK -eq 5 ] || [ $OMPI_COMM_WORLD_RANK -eq 6 ] || [ $OMPI_COMM_WORLD_RANK -eq 7 ]; then
# if [ $OMPI_COMM_WORLD_RANK -eq 0 ] || [ $OMPI_COMM_WORLD_RANK -eq 1 ] || [ $OMPI_COMM_WORLD_RANK -eq 2 ] || [ $OMPI_COMM_WORLD_RANK -eq 3 ] || [ $OMPI_COMM_WORLD_RANK -eq 4 ] || [ $OMPI_COMM_WORLD_RANK -eq 5 ] || [ $OMPI_COMM_WORLD_RANK -eq 6 ] || [ $OMPI_COMM_WORLD_RANK -eq 7 ] || [ $OMPI_COMM_WORLD_RANK -eq 16 ]; then
