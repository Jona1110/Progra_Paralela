#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <chrono>
#include <iomanip>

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

void insertar_palabra(std::vector<EntradaHash>& tabla, const char* inicio, size_t len) {
    if (len == 0 || len >= MAX_LEN_PALABRA) return;
    uint64_t h = calcular_fnv1a(inicio, len);
    size_t idx = h & (TABLA_CAPACIDAD - 1);

    while (true) {
        if (!tabla[idx].ocupada) {
            tabla[idx].ocupada = true;
            tabla[idx].hash = h;
            tabla[idx].conteo = 1;
            std::memcpy(tabla[idx].palabra, inicio, len);
            tabla[idx].palabra[len] = '\0';
            return;
        }
        if (tabla[idx].hash == h && std::strncmp(tabla[idx].palabra, inicio, len) == 0 && tabla[idx].palabra[len] == '\0') {
            tabla[idx].conteo++;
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
        std::cerr << "Error al leer los datos del archivo.\n";
        return 1;
    }
    archivo.close();

    std::vector<EntradaHash> tabla(TABLA_CAPACIDAD);

    auto t_inicio = std::chrono::high_resolution_clock::now();

    size_t i = 0;
    while (i < tamano) {
        while (i < tamano && es_espacio(texto[i])) {
            ++i;
        }
        size_t inicio_palabra = i;
        while (i < tamano && !es_espacio(texto[i])) {
            ++i;
        }
        if (i > inicio_palabra) {
            insertar_palabra(tabla, &texto[inicio_palabra], i - inicio_palabra);
        }
    }

    auto t_fin = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> duracion = t_fin - t_inicio;

    std::vector<std::pair<std::string, uint64_t>> resultados;
    uint64_t total_palabras = 0;
    for (const auto& entrada : tabla) {
        if (entrada.ocupada) {
            resultados.emplace_back(entrada.palabra, entrada.conteo);
            total_palabras += entrada.conteo;
        }
    }
    std::sort(resultados.begin(), resultados.end());

    std::ofstream salida("resultados_secuencial.txt");
    std::cout << "====================================================\n";
    std::cout << "         FRECUENCIA DE PALABRAS (SECUENCIAL)        \n";
    std::cout << "====================================================\n";
    for (const auto& par : resultados) {
        std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
        salida << par.first << " : " << par.second << "\n";
    }
    salida.close();

    std::cout << "----------------------------------------------------\n";
    std::cout << "Total de palabras procesadas : " << total_palabras << "\n";
    std::cout << "Palabras distintas           : " << resultados.size() << "\n";
    std::cout << "Resultados guardados en      : resultados_secuencial.txt\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n>>> TIEMPO DE PROCESAMIENTO SECUENCIAL: "
              << duracion.count() << " s (" << duracion.count() * 1000.0 << " ms)\n";

    return 0;
}