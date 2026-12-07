CUDA_HOME = /usr/local/cuda
NVCC = $(CUDA_HOME)/bin/nvcc
NVCCFLAGS = -O3 -arch=sm_75 -lineinfo
CC = gcc
CFLAGS = -O2 -std=c11 -Wall -Wextra -Wpedantic

all: linac_gf2

# Compile the host as C
# use nvcc to link the CUDA Runtime and device code
linac_gf2: main.o matrix.o tests/cases.o gpu_reduce.o
	$(NVCC) $(NVCCFLAGS) $^ -o $@

main.o: main.c matrix.h gpu_reduce.h tests/cases.h
	$(CC) $(CFLAGS) -c $< -o $@

matrix.o: matrix.c matrix.h
	$(CC) $(CFLAGS) -c $< -o $@

tests/cases.o: tests/cases.c tests/cases.h matrix.h random.h
	$(CC) $(CFLAGS) -c $< -o $@

gpu_reduce.o: gpu_reduce.cu gpu_reduce.h row_reduce_gf2.cuh matrix.h
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

generate_matrix: generate_matrix.c matrix.o random.h
	$(CC) $(CFLAGS) generate_matrix.c matrix.o -o $@

tests/cpu_test: tests/cpu_test.c tests/cases.o matrix.o
	$(CC) $(CFLAGS) tests/cpu_test.c tests/cases.o matrix.o -o $@

cpu-test: tests/cpu_test
	./tests/cpu_test

clean:
	rm -f linac_gf2 generate_matrix main.o matrix.o gpu_reduce.o tests/cases.o tests/cpu_test tests/cpu_test_input.tmp

.PHONY: all cpu-test clean
