/**
 * Modalidad 4: Contador de Palabras - CUDA (GPU)
 * Compilación: nvcc -O3 cuda.cu -o cuda
 * Ejecución:   ./cuda datos_palabras.txt
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <cuda_runtime.h>

constexpr int TABLA_CAPACIDAD = 2048; // Potencia de 2 (cabe cómodamente en Shared Memory)
constexpr int BLOCK_SIZE = 256;

struct RanuraGPU {
    unsigned long long hash;
    unsigned long long conteo;
    int pos_ejemplo; // Índice en el arreglo de texto donde aparece esta palabra
    int longitud;
};

__device__ __forceinline__ bool es_espacio_dev(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

__device__ __forceinline__ unsigned long long fnv1a_dev(const char* texto, size_t inicio, int len) {
    unsigned long long h = 14695981039346656037ULL;
    for (int i = 0; i < len; ++i) {
        h ^= static_cast<unsigned char>(texto[inicio + i]);
        h *= 1099511628211ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

__device__ void insertar_en_tabla(RanuraGPU* tabla, unsigned long long h, int pos, int len, unsigned long long cantidad) {
    int idx = static_cast<int>(h & (TABLA_CAPACIDAD - 1));

    for (int intento = 0; intento < TABLA_CAPACIDAD; ++intento) {
        unsigned long long previo = atomicCAS(&tabla[idx].hash, 0ULL, h);
        if (previo == 0ULL) {
            tabla[idx].pos_ejemplo = pos;
            tabla[idx].longitud = len;
            atomicAdd(&tabla[idx].conteo, cantidad);
            return;
        }
        if (previo == h) {
            atomicAdd(&tabla[idx].conteo, cantidad);
            return;
        }
        idx = (idx + 1) & (TABLA_CAPACIDAD - 1);
    }
}

__global__ void kernel_contar_palabras(const char* texto, size_t tamano, RanuraGPU* tabla_global) {
    __shared__ RanuraGPU tabla_compartida[TABLA_CAPACIDAD];

    // Inicializar memoria compartida del bloque
    for (int i = threadIdx.x; i < TABLA_CAPACIDAD; i += blockDim.x) {
        tabla_compartida[i].hash = 0ULL;
        tabla_compartida[i].conteo = 0ULL;
        tabla_compartida[i].pos_ejemplo = -1;
        tabla_compartida[i].longitud = 0;
    }
    __syncthreads();

    // Grid-stride loop sobre todo el arreglo de caracteres
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = gridDim.x * blockDim.x;

    for (size_t i = tid; i < tamano; i += stride) {
        if (!es_espacio_dev(texto[i]) && (i == 0 || es_espacio_dev(texto[i - 1]))) {
            int len = 0;
            while ((i + len) < tamano && !es_espacio_dev(texto[i + len])) {
                ++len;
            }
            unsigned long long h = fnv1a_dev(texto, i, len);
            insertar_en_tabla(tabla_compartida, h, static_cast<int>(i), len, 1ULL);
        }
    }
    __syncthreads();

    // Volcar memoria compartida del bloque hacia la memoria global
    for (int i = threadIdx.x; i < TABLA_CAPACIDAD; i += blockDim.x) {
        if (tabla_compartida[i].hash != 0ULL && tabla_compartida[i].conteo > 0ULL) {
            insertar_en_tabla(tabla_global,
                              tabla_compartida[i].hash,
                              tabla_compartida[i].pos_ejemplo,
                              tabla_compartida[i].longitud,
                              tabla_compartida[i].conteo);
        }
    }
}

int main(int argc, char* argv[]) {
    std::string ruta_entrada = (argc > 1) ? argv[1] : "datos_palabras.txt";

    // Consultar propiedades de la GPU
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    int num_bloques = prop.multiProcessorCount * 8;

    std::cout << "GPU detectada: " << prop.name
              << " (" << prop.multiProcessorCount << " SMs, "
              << (prop.totalGlobalMem / (1024 * 1024)) << " MB VRAM)\n";
    std::cout << "Configuracion del kernel: " << num_bloques << " bloques x "
              << BLOCK_SIZE << " hilos = " << (num_bloques * BLOCK_SIZE) << " hilos\n\n";

    // 1. Lectura del archivo al arreglo en CPU (NO SE MIDE)
    std::ifstream archivo(ruta_entrada, std::ios::binary | std::ios::ate);
    if (!archivo) {
        std::cerr << "Error al abrir el archivo: " << ruta_entrada << "\n";
        return 1;
    }
    size_t tamano = static_cast<size_t>(archivo.tellg());
    archivo.seekg(0, std::ios::beg);

    std::vector<char> h_texto(tamano);
    if (!archivo.read(h_texto.data(), tamano)) {
        std::cerr << "Error al leer los datos.\n";
        return 1;
    }
    archivo.close();

    // Reserva de memoria en GPU
    char* d_texto = nullptr;
    RanuraGPU* d_tabla = nullptr;
    cudaMalloc(&d_texto, tamano * sizeof(char));
    cudaMalloc(&d_tabla, TABLA_CAPACIDAD * sizeof(RanuraGPU));

    cudaEvent_t ev_inicio, ev_fin;
    cudaEventCreate(&ev_inicio);
    cudaEventCreate(&ev_fin);

    // 2. Procesamiento CUDA: Host->Device + Kernel + Device->Host (SÍ SE MIDE)
    auto t_total_inicio = std::chrono::high_resolution_clock::now();

    cudaMemset(d_tabla, 0, TABLA_CAPACIDAD * sizeof(RanuraGPU));
    cudaMemcpy(d_texto, h_texto.data(), tamano * sizeof(char), cudaMemcpyHostToDevice);

    cudaEventRecord(ev_inicio);
    kernel_contar_palabras<<<num_bloques, BLOCK_SIZE>>>(d_texto, tamano, d_tabla);
    cudaEventRecord(ev_fin);
    cudaEventSynchronize(ev_fin);

    float ms_kernel = 0.0f;
    cudaEventElapsedTime(&ms_kernel, ev_inicio, ev_fin);

    std::vector<RanuraGPU> h_tabla(TABLA_CAPACIDAD);
    cudaMemcpy(h_tabla.data(), d_tabla, TABLA_CAPACIDAD * sizeof(RanuraGPU), cudaMemcpyDeviceToHost);

    auto t_total_fin = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duracion_total = t_total_fin - t_total_inicio;

    // 3. Reconstrucción de palabras, ordenamiento e impresión (NO SE MIDE)
    std::vector<std::pair<std::string, uint64_t>> resultados;
    uint64_t total_palabras = 0;

    for (const auto& ranura : h_tabla) {
        if (ranura.hash != 0ULL && ranura.conteo > 0ULL && ranura.pos_ejemplo >= 0) {
            std::string palabra(&h_texto[ranura.pos_ejemplo], ranura.longitud);
            resultados.emplace_back(palabra, ranura.conteo);
            total_palabras += ranura.conteo;
        }
    }
    std::sort(resultados.begin(), resultados.end());

    std::ofstream salida("resultados_cuda.txt");
    std::cout << "====================================================\n";
    std::cout << "          FRECUENCIA DE PALABRAS (CUDA)             \n";
    std::cout << "====================================================\n";
    for (const auto& par : resultados) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        salida << par.first << " : " << par.second << "\n";
    }
    salida.close();

    std::cout << "----------------------------------------------------\n";
    std::cout << "Total de palabras procesadas : " << total_palabras << "\n";
    std::cout << "Palabras distintas           : " << resultados.size() << "\n";
    std::cout << "Resultados guardados en      : resultados_cuda.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Tiempo solo de kernel GPU    : " << (ms_kernel / 1000.0) << " s (" << ms_kernel << " ms)\n";
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO CUDA (con copias CPU<->GPU): "
              << duracion_total.count() << " s (" << duracion_total.count() * 1000.0 << " ms)\n";

    cudaEventDestroy(ev_inicio);
    cudaEventDestroy(ev_fin);
    cudaFree(d_texto);
    cudaFree(d_tabla);

    return 0;
}