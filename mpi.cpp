#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <iomanip>
#include <mpi.h>

constexpr size_t TABLA_CAPACIDAD = 4096;
constexpr size_t MAX_LEN_PALABRA = 64;

struct EntradaHash {
    uint64_t hash = 0;
    uint64_t conteo = 0;
    char palabra[MAX_LEN_PALABRA] = {0};
    bool ocupada = false;
};

struct RegistroSerializado {
    char palabra[MAX_LEN_PALABRA];
    uint64_t conteo;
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
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char nombre_host[MPI_MAX_PROCESSOR_NAME];
    int len_host;
    MPI_Get_processor_name(nombre_host, &len_host);

    std::string ruta_entrada = (argc > 1) ? argv[1] : "datos_palabras.txt";
    bool solo_red = (argc > 2 && std::string(argv[2]) == "--solo-red");

    std::vector<char> texto_completo;
    std::vector<int> sendcounts(size, 0);
    std::vector<int> displs(size, 0);

    if (rank == 0) {
        std::cout << "Procesos MPI activos: " << size << "\n";
        std::ifstream archivo(ruta_entrada, std::ios::binary | std::ios::ate);
        if (!archivo) {
            std::cerr << "Error al abrir archivo en nodo maestro: " << ruta_entrada << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        size_t tamano = static_cast<size_t>(archivo.tellg());
        archivo.seekg(0, std::ios::beg);
        texto_completo.resize(tamano);
        archivo.read(texto_completo.data(), tamano);
        archivo.close();

        int trabajadores = (solo_red && size > 1) ? (size - 1) : size;
        int primer_rank = (solo_red && size > 1) ? 1 : 0;
        size_t bloque_base = tamano / trabajadores;
        size_t cursor = 0;

        for (int r = primer_rank; r < size; ++r) {
            size_t inicio = cursor;
            size_t fin = (r == size - 1) ? tamano : std::min(tamano, inicio + bloque_base);
            while (fin < tamano && !es_espacio(texto_completo[fin])) {
                ++fin;
            }
            displs[r] = static_cast<int>(inicio);
            sendcounts[r] = static_cast<int>(fin - inicio);
            cursor = fin;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double t_inicio = MPI_Wtime();

    int mi_tamano = 0;
    MPI_Scatter(sendcounts.data(), 1, MPI_INT, &mi_tamano, 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<char> mi_texto(mi_tamano);
    MPI_Scatterv(texto_completo.data(), sendcounts.data(), displs.data(), MPI_CHAR,
                 mi_texto.data(), mi_tamano, MPI_CHAR, 0, MPI_COMM_WORLD);

    double t_comp_inicio = MPI_Wtime();
    std::vector<EntradaHash> tabla_local(TABLA_CAPACIDAD);
    uint64_t mis_palabras = 0;

    int i = 0;
    while (i < mi_tamano) {
        while (i < mi_tamano && es_espacio(mi_texto[i])) {
            ++i;
        }
        int inicio_palabra = i;
        while (i < mi_tamano && !es_espacio(mi_texto[i])) {
            ++i;
        }
        if (i > inicio_palabra) {
            insertar_palabra(tabla_local, &mi_texto[inicio_palabra], i - inicio_palabra, 1);
            mis_palabras++;
        }
    }
    double t_comp_fin = MPI_Wtime();
    double mi_tiempo_computo = t_comp_fin - t_comp_inicio;

    std::vector<RegistroSerializado> mis_registros;
    for (const auto& e : tabla_local) {
        if (e.ocupada) {
            RegistroSerializado reg{};
            std::strncpy(reg.palabra, e.palabra, MAX_LEN_PALABRA - 1);
            reg.conteo = e.conteo;
            mis_registros.push_back(reg);
        }
    }

    int num_distintas_local = static_cast<int>(mis_registros.size());
    std::vector<int> recv_counts(size, 0);
    MPI_Gather(&num_distintas_local, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<int> recv_displs(size, 0);
    int total_registros = 0;
    if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            recv_displs[r] = total_registros * sizeof(RegistroSerializado);
            recv_counts[r] *= sizeof(RegistroSerializado);
            total_registros += (recv_counts[r] / sizeof(RegistroSerializado));
        }
    }

    std::vector<RegistroSerializado> todos_registros(total_registros);
    MPI_Gatherv(mis_registros.data(), num_distintas_local * sizeof(RegistroSerializado), MPI_BYTE,
                todos_registros.data(), recv_counts.data(), recv_displs.data(), MPI_BYTE,
                0, MPI_COMM_WORLD);

    std::vector<EntradaHash> tabla_global(TABLA_CAPACIDAD);
    if (rank == 0) {
        for (const auto& reg : todos_registros) {
            insertar_palabra(tabla_global, reg.palabra, std::strlen(reg.palabra), reg.conteo);
        }
    }

    double t_fin = MPI_Wtime();
    double tiempo_total_mpi = t_fin - t_inicio;

    std::vector<uint64_t> palabras_nodos(size, 0);
    std::vector<double> tiempos_nodos(size, 0.0);
    std::vector<char> hosts_nodos(size * MPI_MAX_PROCESSOR_NAME, 0);

    MPI_Gather(&mis_palabras, 1, MPI_UINT64_T, palabras_nodos.data(), 1, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Gather(&mi_tiempo_computo, 1, MPI_DOUBLE, tiempos_nodos.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Gather(nombre_host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts_nodos.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::vector<std::pair<std::string, uint64_t>> resultados;
        uint64_t total_palabras = 0;
        for (const auto& e : tabla_global) {
            if (e.ocupada) {
                resultados.emplace_back(e.palabra, e.conteo);
                total_palabras += e.conteo;
            }
        }
        std::sort(resultados.begin(), resultados.end());

        std::ofstream salida("resultados_mpi.txt");
        std::cout << "====================================================\n";
        std::cout << "          FRECUENCIA DE PALABRAS (MPI)              \n";
        std::cout << "====================================================\n";
        for (const auto& par : resultados) {
            std::cout << std::left << std::setw(20) << par.first << " : " << par.second << "\n";
            salida << par.first << " : " << par.second << "\n";
        }
        salida.close();

        std::cout << "----------------------------------------------------\n";
        double max_computo = 0.0;
        for (int r = 0; r < size; ++r) {
            const char* h_name = &hosts_nodos[r * MPI_MAX_PROCESSOR_NAME];
            std::cout << "Proceso " << r << " (" << h_name << "): "
                      << palabras_nodos[r] << " palabras, computo "
                      << std::fixed << std::setprecision(6) << tiempos_nodos[r] << " s\n";
            if (tiempos_nodos[r] > max_computo) max_computo = tiempos_nodos[r];
        }
        std::cout << "----------------------------------------------------\n";
        std::cout << "Total de palabras procesadas : " << total_palabras << "\n";
        std::cout << "Palabras distintas           : " << resultados.size() << "\n";
        std::cout << "Computo (nodo mas lento)     : " << max_computo << " s\n";
        std::cout << "Comunicacion por red         : " << (tiempo_total_mpi - max_computo) << " s\n";
        std::cout << "Resultados guardados en      : resultados_mpi.txt\n";
        std::cout << "\n>>> TIEMPO DE PROCESAMIENTO MPI (" << size << " procesos): "
                  << tiempo_total_mpi << " s (" << tiempo_total_mpi * 1000.0 << " ms)\n";
    }

    MPI_Finalize();
    return 0;
}