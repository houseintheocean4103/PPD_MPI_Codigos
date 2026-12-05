#include <mpi.h>      /* Bibliotecas */
#include <stdio.h>
#include <stdlib.h>

/* Preenche as matrizes com valores determinísticos */
void preencher(double *M, int n, int tipo) {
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
        return EXIT_FAILURE;  /* Tratamento de erro */
    }

    int linhas = n / size;
    int quantidade = linhas * n;

    double *A = NULL;
    double *B = NULL;
    double *C = NULL;

    /* Matrizes e blocos locais */
    double *parteA = malloc(quantidade * sizeof(double));
    double *parteB = malloc(n * n * sizeof(double));
    double *parteC = malloc(quantidade * sizeof(double));

    if (!parteA || !parteB || !parteC) {
        fprintf(stderr, "Erro de alocação no processo %d.\n", rank);
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* Processo principal */
    if (rank == 0) {

        A = malloc(n * n * sizeof(double));
        B = malloc(n * n * sizeof(double));
        C = malloc(n * n * sizeof(double));

        if (!A || !B || !C)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);

        /* Inicializa as matrizes */
        preencher(A, n, 0);
        preencher(B, n, 1);

        /* Copia as primeiras linhas para o próprio processo */
        for (int i = 0; i < quantidade; i++)
            parteA[i] = A[i];

        /* Envia os blocos de A e a matriz B aos trabalhadores */
        for (int p = 1; p < size; p++) {

            MPI_Send(
                A + p * quantidade,
                quantidade,
                MPI_DOUBLE,
                p,
                10,
                MPI_COMM_WORLD
            );

            MPI_Send(
                B,
                n * n,
                MPI_DOUBLE,
                p,
                11,
                MPI_COMM_WORLD
            );
        }

        /* Copia B para a área local do processo principal */
        for (int i = 0; i < n * n; i++)
            parteB[i] = B[i];
    }

    /* Processos trabalhadores */
    else {

        /* Recebe o bloco correspondente de A */
        MPI_Recv(
            parteA,
            quantidade,
            MPI_DOUBLE,
            0,
            10,
            MPI_COMM_WORLD,
            MPI_STATUS_IGNORE
        );

        /* Recebe a matriz B completa */
        MPI_Recv(
            parteB,
            n * n,
            MPI_DOUBLE,
            0,
            11,
            MPI_COMM_WORLD,
            MPI_STATUS_IGNORE
        );
    }

    /* Multiplicação paralela das matrizes */
    for (int i = 0; i < linhas; i++) {

        for (int j = 0; j < n; j++) {

            double soma = 0.0;

            for (int k = 0; k < n; k++) {

                soma += parteA[i * n + k] *
                        parteB[k * n + j];
            }

            parteC[i * n + j] = soma;
        }
    }

    /* Reunião dos resultados no processo principal */
    if (rank == 0) {

        /* Copia o resultado calculado pelo próprio processo */
        for (int i = 0; i < quantidade; i++)
            C[i] = parteC[i];

        /* Recebe os resultados dos demais processos */
        for (int p = 1; p < size; p++) {

            MPI_Recv(
                C + p * quantidade,
                quantidade,
                MPI_DOUBLE,
                p,
                12,
                MPI_COMM_WORLD,
                MPI_STATUS_IGNORE
            );
        }

        /* Exibe a matriz resultante */
        printf("\nResultado C (%dx%d):\n", n, n);

        for (int i = 0; i < n; i++) {

            for (int j = 0; j < n; j++) {
                printf("%8.2f ", C[i * n + j]);
            }

            printf("\n");
        }
    }

    /* Processos trabalhadores enviam seus resultados */
    else {

        MPI_Send(
            parteC,
            quantidade,
            MPI_DOUBLE,
            0,
            12,
            MPI_COMM_WORLD
        );
    }

    /* Liberação da memória */
    free(parteA);
    free(parteB);
    free(parteC);

    if (rank == 0) {
        free(A);
        free(B);
        free(C);
    }

    MPI_Finalize();  /* Finalização do serviço */

    return EXIT_SUCCESS;
}
