import taichi as ti
import numpy as np
import time
import csv
import platform
import os

# Inicialização: Tenta CUDA, depois Vulkan (AMD/Intel), depois CPU
ti.init(arch=ti.vulkan, device_memory_fraction=0.6)

@ti.kernel
def matmul_tiled(A: ti.types.ndarray(), B: ti.types.ndarray(), C: ti.types.ndarray(), n: ti.i32):
    # Algoritmo de multiplicação de matrizes com foco em paralelismo massivo
    for i, j in ti.ndrange(n, n):
        acc = 0.0
        for k in range(n):
            acc += A[i, k] * B[k, j]
        C[i, j] = acc

def executar_experimento(dimensao, iteracoes=3):
    # Setup de dados na RAM
    A_np = np.random.rand(dimensao, dimensao).astype(np.float32)
    B_np = np.random.rand(dimensao, dimensao).astype(np.float32)

    # --- TESTE CPU (NumPy Otimizado) ---
    tempos_cpu = []
    for _ in range(iteracoes):
        inicio = time.perf_counter()
        _ = np.dot(A_np, B_np)
        tempos_cpu.append((time.perf_counter() - inicio) * 1000)
    cpu_final = np.mean(tempos_cpu)

    # --- TESTE GPU (Cálculo Puro na VRAM) ---
    A_vram = ti.ndarray(ti.f32, (dimensao, dimensao))
    B_vram = ti.ndarray(ti.f32, (dimensao, dimensao))
    C_vram = ti.ndarray(ti.f32, (dimensao, dimensao))
    
    # Transferência (fora do cronômetro de cálculo)
    A_vram.from_numpy(A_np)
    B_vram.from_numpy(B_np)

    # Aquecimento (Warm-up)
    matmul_tiled(A_vram, B_vram, C_vram, dimensao)
    ti.sync()

    tempos_gpu = []
    for _ in range(iteracoes):
        inicio = time.perf_counter()
        matmul_tiled(A_vram, B_vram, C_vram, dimensao)
        ti.sync()
        tempos_gpu.append((time.perf_counter() - inicio) * 1000)
    gpu_final = np.mean(tempos_gpu)

    return cpu_final, gpu_final

if __name__ == "__main__":
    # Criar pasta de logs se não existir
    if not os.path.exists('logs'): os.makedirs('logs')
    
    ID_MAQUINA = platform.node() # Nome do PC para o arquivo
    arquivo_saida = f"logs/resultado_{ID_MAQUINA}.csv"
    
    dimensoes = [1024, 2048, 4096, 8192]
    
    print(f"\n--- INICIANDO BENCHMARK: {ID_MAQUINA} ---")
    
    with open(arquivo_saida, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Dimensao", "CPU_ms", "GPU_ms", "Speedup"])

        for d in dimensoes:
            print(f"Testando matriz {d}x{d}...")
            t_cpu, t_gpu = executar_experimento(d)
            speedup = t_cpu / t_gpu
            writer.writerow([d, f"{t_cpu:.2f}", f"{t_gpu:.2f}", f"{speedup:.2f}"])
            print(f"  > CPU: {t_cpu:.2f}ms | GPU: {t_gpu:.2f}ms | Ganho: {speedup:.2f}x")

    print(f"\n[SUCESSO] Relatório salvo em: {arquivo_saida}")