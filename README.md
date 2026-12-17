# Задача Дирихле для уравнения Пуассона в эллипсе

Вариант 10. В области $x^2 + 4y^2 < 1$ решается уравнение $-\Delta u = 1$
с условием $u = \sin(x+y)$ на границе эллипса.

Метод фиктивных областей позволяет проводить расчеты на прямоугольной сетке.
Используются пятиузловая разностная схема и метод сопряженных градиентов
с диагональным предобуславливанием. Вычисления выполняются в двойной точности.

| Этап | Реализация | Исходные файлы |
|---|---|---|
| 1 | Последовательная программа и OpenMP | [poisson_seq.cpp](stage1/submission/poisson_seq.cpp), [poisson_omp.cpp](stage1/submission/poisson_omp.cpp) |
| 2 | MPI с двумерным разбиением сетки | [main.cpp](src/main.cpp), [solver.hpp](src/solver.hpp) |
| 3 | MPI с OpenMP внутри каждого процесса | [main.cpp](src/main.cpp), [solver.hpp](src/solver.hpp) |

## Сборка

Для Linux или WSL нужны GNU Make, компилятор C++11 с OpenMP и библиотека MPI.
Команды выполняются из корня репозитория. Примеры проверены с GCC и Open MPI.

```bash
make all
```

Эта команда собирает четыре версии из общих исходников в `src/` и модульные
тесты. Для сборки без MPI достаточно `make local`.

Самостоятельные программы первого этапа можно собрать отдельно.

```bash
mkdir -p build
g++ -O3 -std=c++11 stage1/submission/poisson_seq.cpp -o build/stage1_seq
g++ -O3 -std=c++11 -fopenmp stage1/submission/poisson_omp.cpp -o build/stage1_omp
```

## Пример расчета на сетке 80 × 80

После обеих сборок можно сопоставить решения всех четырех программ.
В последней команде каждый из двух MPI-процессов использует четыре нити OpenMP.

```bash
./build/stage1_seq --M 80 --N 80 --solution seq.csv --history seq_history.csv
./build/stage1_omp --M 80 --N 80 --threads 4 --solution omp.csv
mpirun -np 2 ./build/poisson_mpi --M 80 --N 80 --solution mpi.csv
mpirun -np 2 ./build/poisson_hybrid --M 80 --N 80 --threads 4 --solution hybrid.csv
```

`--M` и `--N` задают число интервалов по каждой оси. В файле решения
столбец `w` содержит значения решения, а `inside` отмечает узлы внутри
эллипса. Параметр `--history` сохраняет ход итераций. В стандартный вывод
поступает строка JSON с числом итераций, относительной невязкой, временем
решения в секундах и признаком сходимости `converged`.
