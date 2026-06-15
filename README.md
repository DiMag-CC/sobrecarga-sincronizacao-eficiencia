# Amdahl na Prática: Avaliação de Sobrecarga de Sincronização e Eficiência de SMT em Ambientes Virtualizados (WSL2)

Repositório de reprodutibilidade científica do artigo:

> **Amdahl na Prática: Avaliação de Sobrecarga de Sincronização e Eficiência de SMT em Ambientes Virtualizados (WSL2)**
> Diego Magnata — CESAR School, Recife, PE, Brasil

## Resumo

Este artigo apresenta um estudo empírico de overhead de sincronização e gerenciamento de threads em multiplicação de matrizes densas (1200×1200, `double`), executada no Windows 11 com WSL2, usando um processador Intel Core Ultra 7 155H (11 núcleos físicos, 22 threads lógicas via SMT, arquitetura híbrida P-core/E-core).

Principais achados:

- **Ajuste de Amdahl**: p = 0,877 ± 0,017 via regressão não-linear sobre 7 pontos de dados
- **Pico de speedup em n=11** (igual ao número de núcleos físicos), seguido de queda absoluta para n=16 e n=22 — padrão não-monotônico
- **Instabilidade crescente**: CV das medições cresce de 3–7% (n ≤ 11) para 12–24% (n ≥ 16)

## Estrutura do Repositório

```
repository/
├── README.md                   # Este arquivo
├── LICENSE                     # Licença MIT
├── requirements.txt            # Dependências Python
├── pyproject.toml              # Configuração do projeto
├── .gitignore
├── config/
│   └── experiment_config.yaml  # Parâmetros do experimento
├── data/
│   ├── raw/
│   │   └── resultados.csv      # Dados brutos: 35 linhas (7×5)
│   └── processed/              # Gerado pela análise
├── src/
│   ├── benchmark/
│   │   └── benchmark.c         # Código C/OpenMP do benchmark
│   ├── analysis/
│   │   ├── metrics.py          # Speedup, eficiência, CV
│   │   ├── amdahl_fit.py       # Regressão não-linear de Amdahl
│   │   └── statistics.py       # Estatísticas descritivas, cache
│   └── visualization/
│       └── plots.py            # Todas as figuras do artigo
├── scripts/
│   ├── compile_and_run.sh      # Compilar e executar benchmark C
│   └── run_analysis.py         # Pipeline completo de análise
├── tests/
│   └── test_analysis.py        # Testes automatizados
├── results/
│   ├── tables/                 # Tabelas geradas (CSV + LaTeX)
│   ├── figures/                # Figuras geradas (PNG)
│   └── logs/                   # Logs de execução
└── docs/
```

## Dependências

### Python (análise)
```
numpy>=1.24.0
pandas>=2.0.0
scipy>=1.10.0
matplotlib>=3.7.0
pyyaml>=6.0
pytest>=7.3.0
```

### C (benchmark, opcional)
- GCC 11+ com suporte a OpenMP
- Linux ou WSL2

## Instalação

```bash
# Clonar o repositório
git clone https://github.com/<usuario>/amdahl-wsl2-smt.git
cd amdahl-wsl2-smt

# Criar ambiente virtual e instalar dependências
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Execução

### 1. Reproduzir a análise completa (a partir dos dados existentes)

```bash
python scripts/run_analysis.py
```

Isto gera:
- `results/tables/table2_results.csv` — Tabela 2 do artigo
- `results/tables/table2_results.tex` — Versão LaTeX
- `results/tables/table3_cache.csv` — Análise de cache L3
- `results/tables/amdahl_fit_summary.csv` — Parâmetros do ajuste
- `results/figures/figure1_speedup_efficiency.png` — Figura 1 (a,b)
- `results/figures/figure_cv_analysis.png` — Análise de CV
- `results/figures/figure_cache_contention.png` — Contenção de cache
- `results/figures/figure_gap_analysis.png` — Gap Amdahl vs. observado
- `results/logs/analysis.log` — Log completo

### 2. Re-executar o benchmark C (requer WSL2 + GCC)

```bash
chmod +x scripts/compile_and_run.sh
./scripts/compile_and_run.sh
```

Isto compila `src/benchmark/benchmark.c` e executa todas as 35 medições, salvando em `data/raw/resultados.csv`.

### 3. Executar testes

```bash
pytest tests/ -v
```

## Metodologia

| Parâmetro | Valor |
|---|---|
| Workload | Multiplicação de matrizes 1200×1200 (`double`) |
| Paralelização | OpenMP `#pragma omp parallel for schedule(static)` |
| Threads testadas | n ∈ {1, 2, 4, 8, 11, 16, 22} |
| Repetições | 5 medições + 2 warm-up (descartadas) |
| Timer | `clock_gettime(CLOCK_MONOTONIC)` |
| Semente | 42 + índice_repetição |
| Compilação | `gcc -O3 -march=native -fopenmp` |

## Fórmulas

**Speedup:**
```
S(n) = T(1) / T(n)
```

**Eficiência:**
```
E(n) = S(n) / n × 100%
```

**Lei de Amdahl:**
```
S(n) = 1 / ((1-p) + p/n)
```

**Modelo com overhead:**
```
T(n) = T_par/n + T_ov(n)
```

## Resultados Principais

| n | T(n) (s) | DP (s) | CV (%) | Speedup | Ef. (%) |
|---|----------|--------|--------|---------|---------|
| 1 | 1.2439 | 0.0879 | 7.1 | 1.000 | 100.00 |
| 2 | 0.6504 | 0.0238 | 3.7 | 1.912 | 95.62 |
| 4 | 0.3670 | 0.0128 | 3.5 | 3.389 | 84.73 |
| 8 | 0.2141 | 0.0079 | 3.7 | 5.811 | 72.64 |
| 11 | 0.2108 | 0.0097 | 4.6 | 5.902 | 53.66 |
| 16 | 0.2273 | 0.0275 | 12.1 | 5.472 | 34.20 |
| 22 | 0.2556 | 0.0623 | 24.4 | 4.867 | 22.12 |

**Ajuste Amdahl:** p = 0,877 ± 0,017 → S_max ≈ 8,1x

## Testes

Os testes validam:
- Fórmulas de métricas (speedup, eficiência, CV)
- Reprodutibilidade dos valores da Tabela 2
- Ajuste de Amdahl (p ≈ 0.877)
- Padrão não-monotônico (S(11) > S(22))
- Padrão de gap (negativo para n ≤ 11, positivo para n ≥ 16)
- Análise de cache e variância
- Sensibilidade a outliers (n=22)
- Pipeline completo end-to-end

## Referências

1. Amdahl, G. M. (1967). Validity of the single processor approach to achieving large-scale computing capabilities. AFIPS, 30, 483–485.
2. Gustafson, J. L. (1988). Reevaluating Amdahl's law. Communications of the ACM, 31(5), 532–533.
3. Eyerman, S., & Eeckhout, L. (2014). Revisiting Amdahl's law in the multicore era. ISCA.
4. Bull, J. M. (1999). Measuring synchronisation and scheduling overheads in OpenMP. EWOMP.
5. Treibig, J., Hager, G., & Wellein, G. (2010). Multi-core architectures: Complexities of performance prediction. arXiv:0910.4865.
6. Drepper, U. (2007). What every programmer should know about memory. Red Hat.
7. Intel Corporation (2021). Performance Hybrid Architecture. White paper 349168.
8. Larabel, M. (2023). Linux 6.5 to enhance load balancing for Intel hybrid CPUs. Phoronix.
9. Larabel, M. (2025). The performance cost to Ubuntu WSL2 on Windows 11 25H2. Phoronix.
10. Silberschatz, A., Galvin, P. B., & Gagne, G. (2018). Operating System Concepts (10th ed.). Wiley.

## Licença

MIT License — ver [LICENSE](LICENSE).
