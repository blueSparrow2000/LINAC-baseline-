###########################################################
# Linac original (library code modified to run on GPU server): no bit packing  code execution
###########################################################

# build
make clean
make

# test examples
srun -p class2 -N 1 --gres=gpu:1 bash test.sh

########################## execute Gauss elimination on matrices in datasets_new, datasets_single 7 times each
# before executing below codes, you need to move matrix data to datasets_new, datasets_single folders
# each dataset can be obtained from bit-pack code's generator in https://github.com/blueSparrow2000/Bit-Packed-Binary-Gauss-Elimination

# matrix size m=2n with doubling n
srun -p class2 -N 1 --gres=gpu:1 bash test.sh datasets_new 7 all

# single n=8192 3 kinds - I plan to measure the time taken for each stage! The results—specifically the time elapsed for each trial (trials 1–7)—can be found in the individual .log files located within the 'result' directory.
srun -p class2 -N 1 --gres=gpu:1 bash test.sh datasets_single 7 all



## Files

- gpu_reduce.cu                                  
Manage GPU execution, memory(resource) allocation, kernel launch, CUDA event for timing
- gpu_reduce.h                                  
Declarations of functions and result structures
- row_reduce_gf2.cuh                                  
CUDA converted version of original Linac row_reduce.cu
- main.c                              
Host-side main: option handling, I/O, GPU function calls, result verification, and timing statistics     
- matrix.c, matrix.h                                  
Declare matrix I/O and allocation, RREF verification functions (host side matrix)
- random.h                                  
MT19937 random number generator for randomized matrix
- generate_matrix.c                                  
Generate random binary matrix 
- tests/ cases.c, cases.h, cpu_test.c                                  
Code for testing each matrix for CPU and GPU version
- Makefile, test.sh                                  
Build for TITAN RTX and execute CPU/GPU checks (referenced by class project Makefile & test.sh)


## What is modified?

LINAC original code compiled row_reduce.cu given python input of finite field size.    
Changed code directly compiles GPU code with nvcc, and made testing environment for generating random matrix inputs and validating the resulting RREF.
Specifically, removed variable field option since we only need GF(2) for this project.
Fix matrix element type to uint32_t.
Both code have same 7-Kernels that perform Gauss Elimination.
Since non-zero element is always 1, PivotInverse can be simplified to 1. 
Added REF mode for only forward elimination step.
Added timer.

## LINAC original code link

https://github.com/GDeLaurentis/linac
