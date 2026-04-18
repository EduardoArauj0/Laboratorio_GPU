import numpy as np
import time
import csv
import platform
import os

# Tentar importar bibliotecas de alto desempenho
try:
    import cupy as cp
    NVIDIA_AVAILABLE = True
except ImportError:
    NVIDIA_AVAILABLE = False

def benchmark_nvidia(dimensao, iteracoes):
    # Alocação direta na VRAM usando cuBLAS
    A_gpu = cp.random.random((dimensao, dimensao)).astype(cp.float32)
    B_gpu = cp.random.random((dimensao, dimensao)).astype(cp.float32)
    
    # Warm-up
    _ = cp.matmul(A_gpu, B_gpu)
    cp.cuda.Stream.null.synchronize()

    tempos = []
    for _ in range(iteracoes):
        start = time.perf_counter()
        _ = cp.matmul(A_gpu, B_gpu)
        cp.cuda.Stream.null.synchronize()
        tempos.append((time.perf_counter() - start) * 1000)
    return np.mean(tempos)

def benchmark_cpu(dimensao, iteracoes):
    A = np.random.random((dimensao, dimensao)).astype(np.float32)
    B = np.random.random((dimensao, dimensao)).astype(np.float32)
    
    tempos = []
    for _ in range(iteracoes):
        start = time.perf_counter()
        _ = np.dot(A, B)
        tempos.append((time.perf_counter() - start) * 1000)
    return np.mean(tempos)

if __name__ == "__main__":
    ID_MAQUINA = platform.node()
    dimensoes = [1024, 2048, 4096, 8192]
    
    print(f"\n🚀 TESTE DE PERFORMANCE MÁXIMA: {ID_MAQUINA}")
    
    for d in dimensoes:
        print(f"\nProcessando {d}x{d}...")
        
        # Resultado CPU
        t_cpu = benchmark_cpu(d, 3)
        print(f"  CPU (NumPy/MKL): {t_cpu:.2f} ms")
        
        # Resultado NVIDIA (Se disponível)
        if NVIDIA_AVAILABLE:
            t_gpu = benchmark_nvidia(d, 5)
            speedup = t_cpu / t_gpu
            print(f"  GPU (NVIDIA CuPy): {t_gpu:.2f} ms | GANHO: {speedup:.2f}x")
        else:
            print("  [!] NVIDIA não detectada ou CuPy não instalado.")