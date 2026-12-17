#!/bin/bash
#
# COMP1001 Computer Systems - Assessment 2, Question 3
#
# Compiles q3.c and runs it for N = 128, 256, 512, 1024, 1536 and 2048,
# passing both N and Num_Threads to the executable.
#
# Usage:   ./q3.sh Num_Threads
# Example: ./q3.sh 1     (1 thread)
#          ./q3.sh 4     (4 threads)
# If no thread count is given, 1 thread is used.

NUM_THREADS=${1:-1}

# Compile the C program.
gcc -O3 -fopenmp q3.c -o q3
if [ $? -ne 0 ]; then
    echo "Compilation failed."
    exit 1
fi

echo "=== Starting MMM experiment with $NUM_THREADS thread(s) ==="

for N in 128 256 512 1024 1536 2048
do
    ./q3 $N $NUM_THREADS
done

echo "=== MMM experiment finished for all N values ==="
