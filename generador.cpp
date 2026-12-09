#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstdint>
#include <omp.h>

const std::vector<std::string> VOCABULARIO = {
    "algoritmo", "arquitectura", "balanceo", "barrera", "bloque",
    "cache", "cluster", "concurrencia", "cuda", "datos",
    "distribucion", "eficiencia", "escalabilidad", "granulidad", "gpu",
    "hilo", "kernel", "latencia", "memoria", "mpi",
    "nodo", "nucleo", "openmp", "paralelismo", "sincronizacion"
};

inline uint64_t hash_posicion(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int main(int argc, char* argv[]) {
    uint64_t total_palabras = (argc > 1) ? std::stoull(argv[1]) : 10500000ULL;
    std::string nombre_archivo = (argc > 2) ? argv[2] : "datos_palabras.txt";

    const uint64_t palabras_por_linea = 20;
    uint64_t total_lineas = (total_palabras + palabras_por_linea - 1) / palabras_por_linea;
    size_t vocab_size = VOCABULARIO.size();

    std::vector<std::string> lineas(total_lineas);

    double t_inicio = omp_get_wtime();

    #pragma omp parallel for schedule(static)
    for (uint64_t linea = 0; linea < total_lineas; ++linea) {
        std::string buffer_linea;
        buffer_linea.reserve(260);

        uint64_t inicio_palabra = linea * palabras_por_linea;
        uint64_t fin_palabra = std::min(inicio_palabra + palabras_por_linea, total_palabras);

        for (uint64_t idx = inicio_palabra; idx < fin_palabra; ++idx) {
            size_t palabra_idx = hash_posicion(idx) % vocab_size;
            buffer_linea += VOCABULARIO[palabra_idx];
            if (idx + 1 < fin_palabra) {
                buffer_linea += ' ';
            }
        }
        buffer_linea += '\n';
        lineas[linea] = std::move(buffer_linea);
    }

    std::ofstream archivo(nombre_archivo, std::ios::binary);
    if (!archivo) {
        std::cerr << "Error: No se pudo crear el archivo " << nombre_archivo << "\n";
        return 1;
    }

    uint64_t bytes_totales = 0;
    for (const auto& l : lineas) {
        archivo.write(l.data(), l.size());
        bytes_totales += l.size();
    }
    archivo.close();

    double t_fin = omp_get_wtime();

    std::cout << "Archivo generado exitosamente: " << nombre_archivo << "\n";
    std::cout << "Total de palabras : " << total_palabras << "\n";
    std::cout << "Tamano en disco   : " << bytes_totales << " bytes\n";
    std::cout << "Tiempo generacion : " << (t_fin - t_inicio) << " s\n";

    return 0;
}