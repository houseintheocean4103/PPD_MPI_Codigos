#include <mpi.h>     /* Bibliotecas */
#include <stdio.h>
#include <stdlib.h>


void preencher(double *M, int n, int tipo) {  /* Preenche as matrizes com valores determinísticos */

    for (int i = 0; i < n * n; i++) {

        if (tipo == 0)
            M[i] = (double)(i % 7 + 1);
        else
            M[i] = (double)(i % 5 + 1);
    }
}

int main(int argc, char *argv[]) {

    int rank, size;
    int n = 4;

    MPI_Init(&argc, &argv);  /* Inicializa o serviço */

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Recebe a dimensão das matrizes */
    if (argc > 1)
        n = atoi(argv[1]);

    /* Verifica se a dimensão é válida */
    if (n <= 0 || n % size != 0) {

        if (rank == 0) { 
            printf("Erro: N deve ser positivo e divisível ");
            printf("pelo número de processos.\n");
        }

        MPI_Finalize();
        return EXIT_FAILURE;   /* Tratamento de exceção */
    }

    int linhas = n / size;         /* Declaração de variáveis */
    int quantidade = linhas * n;

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;

    /* Alocação das matrizes e blocos locais */
    double *parteA = malloc(quantidade * sizeof(double));
    double *parteC = malloc(quantidade * sizeof(double));

    B = malloc(n * n * sizeof(double));

    if (!parteA || !parteC || !B) {
        fprintf(stderr, "Erro de alocação no processo %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Processo principal */
    if (rank == 0) {

        A = malloc(n * n * sizeof(double));
        C = malloc(n * n * sizeof(double));

        if (!A || !C)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

        /* Inicializa as matrizes */
        preencher(A, n, 0);
        preencher(B, n, 1);
    }

    /* Distribui a matriz B para todos os processos */
    MPI_Bcast(
        B,
        n * n,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    /* Distribui os blocos de linhas da matriz A */
    MPI_Scatter(
        A,
        quantidade,
        MPI_DOUBLE,
        parteA,
        quantidade,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    for (int i = 0; i < linhas; i++) {  /* Multiplicação paralela das matrizes */

        for (int j = 0; j < n; j++) {

            double soma = 0.0;

            for (int k = 0; k < n; k++) {

                soma += parteA[i * n + k] *
                        B[k * n + j];
            }

            parteC[i * n + j] = soma;
        }
    }

    /* Reúne os resultados no processo principal */
    MPI_Gather(
        parteC,
        quantidade,
        MPI_DOUBLE,
        C,
        quantidade,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    /* Processo principal exibe a matriz resultante */
    if (rank == 0) {

        printf("\nResultado C (%dx%d):\n", n, n);

        for (int i = 0; i < n; i++) {

            for (int j = 0; j < n; j++) {
                printf("%8.2f ", C[i * n + j]);
            }

            printf("\n");
        }
    }

    /* Liberação da memória */
    free(parteA);
    free(parteC);
    free(B);

    if (rank == 0) {
        free(A);
        free(C);
    }

    MPI_Finalize();  /* Finaliza o serviço */

    return EXIT_SUCCESS;
}
