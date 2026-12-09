#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <iomanip>
#include <omp.h>

constexpr size_t TABLA_CAPACIDAD = 4096;
constexpr size_t MAX_LEN_PALABRA = 64;

struct EntradaHash {
    uint64_t hash = 0;
    uint64_t conteo = 0;
    char palabra[MAX_LEN_PALABRA] = {0};
    bool ocupada = false;
};

inline bool es_espacio(char c) {
    return c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

inline uint64_t calcular_fnv1a(const char* str, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(str[i]);
        h *= 1099511628211ULL;
    }
    return (h == 0) ? 1 : h;
}

void insertar_palabra(std::vector<EntradaHash>& tabla, const char* inicio, size_t len, uint64_t cantidad = 1) {
    if (len == 0 || len >= MAX_LEN_PALABRA) return;
    uint64_t h = calcular_fnv1a(inicio, len);
    size_t idx = h & (TABLA_CAPACIDAD - 1);

    while (true) {
        if (!tabla[idx].ocupada) {
            tabla[idx].ocupada = true;
            tabla[idx].hash = h;
            tabla[idx].conteo = cantidad;
            std::memcpy(tabla[idx].palabra, inicio, len);
            tabla[idx].palabra[len] = '\0';
            return;
        }
        if (tabla[idx].hash == h && std::strncmp(tabla[idx].palabra, inicio, len) == 0 && tabla[idx].palabra[len] == '\0') {
            tabla[idx].conteo += cantidad;
            return;
        }
        idx = (idx + 1) & (TABLA_CAPACIDAD - 1);
    }
}

int main(int argc, char* argv[]) {
    std::string ruta_entrada = (argc > 1) ? argv[1] : "datos_palabras.txt";

    std::ifstream archivo(ruta_entrada, std::ios::binary | std::ios::ate);
    if (!archivo) {
        std::cerr << "Error al abrir el archivo: " << ruta_entrada << "\n";
        return 1;
    }
    size_t tamano = static_cast<size_t>(archivo.tellg());
    archivo.seekg(0, std::ios::beg);

    std::vector<char> texto(tamano);
    if (!archivo.read(texto.data(), tamano)) {
        std::cerr << "Error al leer los datos.\n";
        return 1;
    }
    archivo.close();

    int num_hilos = std::max(4, omp_get_num_procs());
    omp_set_num_threads(num_hilos);

    std::vector<EntradaHash> tabla_global(TABLA_CAPACIDAD);
    std::vector<uint64_t> conteo_por_hilo(num_hilos, 0);

    double t_inicio = omp_get_wtime();

    #pragma omp parallel num_threads(num_hilos)
    {
        int tid = omp_get_thread_num();
        int total_threads = omp_get_num_threads();

        size_t bloque = tamano / total_threads;
        size_t inicio = tid * bloque;
        size_t fin = (tid == total_threads - 1) ? tamano : (tid + 1) * bloque;

        if (inicio > 0) {
            while (inicio < tamano && !es_espacio(texto[inicio - 1])) {
                ++inicio;
            }
        }
        if (fin < tamano) {
            while (fin < tamano && !es_espacio(texto[fin - 1])) {
                ++fin;
            }
        }

        std::vector<EntradaHash> tabla_local(TABLA_CAPACIDAD);
        uint64_t palabras_locales = 0;

        size_t i = inicio;
        while (i < fin) {
            while (i < fin && es_espacio(texto[i])) {
                ++i;
            }
            size_t inicio_palabra = i;
            while (i < fin && !es_espacio(texto[i])) {
                ++i;
            }
            if (i > inicio_palabra) {
                insertar_palabra(tabla_local, &texto[inicio_palabra], i - inicio_palabra, 1);
                palabras_locales++;
            }
        }

        conteo_por_hilo[tid] = palabras_locales;

        #pragma omp critical
        {
            for (const auto& entrada : tabla_local) {
                if (entrada.ocupada) {
                    insertar_palabra(tabla_global, entrada.palabra, std::strlen(entrada.palabra), entrada.conteo);
                }
            }
        }
    }

    double t_fin = omp_get_wtime();
    double duracion = t_fin - t_inicio;

    std::vector<std::pair<std::string, uint64_t>> resultados;
    uint64_t total_palabras = 0;
    for (const auto& entrada : tabla_global) {
        if (entrada.ocupada) {
            resultados.emplace_back(entrada.palabra, entrada.conteo);
            total_palabras += entrada.conteo;
        }
    }
    std::sort(resultados.begin(), resultados.end());

    std::ofstream salida("resultados_openmp.txt");
    std::cout << "====================================================\n";
    std::cout << "        FRECUENCIA DE PALABRAS (OpenMP - " << num_hilos << " hilos)\n";
    std::cout << "====================================================\n";
    for (const auto& par : resultados) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        salida << par.first << " : " << par.second << "\n";
    }
    salida.close();

    std::cout << "----------------------------------------------------\n";
    for (int t = 0; t < num_hilos; ++t) {
        std::cout << "Hilo " << t << " proceso " << conteo_por_hilo[t] << " palabras\n";
    }
    std::cout << "----------------------------------------------------\n";
    std::cout << "Total de palabras procesadas : " << total_palabras << "\n";
    std::cout << "Palabras distintas           : " << resultados.size() << "\n";
    std::cout << "Resultados guardados en      : resultados_openmp.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO OpenMP (" << num_hilos << " hilos): "
              << duracion << " s (" << duracion * 1000.0 << " ms)\n";

    return 0;
}