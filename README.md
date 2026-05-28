# -CUDA-Memory-Performance-Analysis-Using-GPU-Kernels-in-Google-Colab-
# Aim

To analyze and compare the performance of different CUDA memory types such as Global Memory, Constant Memory, Shared Memory, and Register Memory using GPU-based parallel programming.

# Algorithm

1. Start the program.
2. Clean and build the CUDA project.
3. Initialize the following parameters:

   * Part ID
   * Kernel types
   * Threads per block
4. Remove the previous output file if it exists.
5. Select one kernel type from:

   * Global
   * Constant
   * Shared
   * Register
6. Select the number of elements per thread:

   * 1, 2, 4, 8, 16, 32, 64
7. Execute the CUDA kernel with:

   * Selected kernel type
   * Elements per thread
   * 128 threads per block
8. Repeat the execution 8 times for accurate benchmarking.
9. Store execution results in `output.txt`.
10. Parse the output using a Python parser script.
11. Generate performance graphs using Gnuplot.
12. Display the benchmarking results.
13. Stop the program.

# Program

```
import os

# Build CUDA project
os.system("make clean build")

# Variables
PART_ID = "RUsi7"

kernels = ["global", "constant", "shared", "register"]

threadsPerBlock = 128

# Remove previous output file
if os.path.exists("output.txt"):
    os.remove("output.txt")

# Execute CUDA kernels
for kernel in kernels:
    for elementsPerThread in [1, 2, 4, 8, 16, 32, 64]:
        for iteration in range(1, 9):

            print(
                f"partId: {PART_ID} "
                f"elements: {elementsPerThread} "
                f"threads: {threadsPerBlock} "
                f"kernel: {kernel}"
            )

            command = (
                f'make run ARGS="-p {PART_ID} '
                f'-m {elementsPerThread} '
                f'-t {threadsPerBlock} '
                f'-k {kernel}" >> output.txt'
            )

            os.system(command)

# Parse output data
os.system("python output_data_parser.py output.txt")

# Generate graph
os.system("gnuplot memory-analysis.plot")

print("\nExecution Completed Successfully")

```

# Output


<img width="1473" height="741" alt="image" src="https://github.com/user-attachments/assets/6f9529cd-7d27-40e2-9bfe-14a151b99977" />


# Result

The CUDA memory analysis program executed successfully in Google Colab using GPU acceleration. Performance benchmarking was completed for Global, Constant, Shared, and Register memory kernels with different elements per thread configurations. A total of 224 executions were performed, and the generated output logs and graphs showed that Shared Memory and Register Memory achieved better performance compared to Global Memory due to lower memory access latency and efficient GPU utilization.

