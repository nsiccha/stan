data {
  int<lower=0> N;
  int<lower=2> K;
  int<lower=0> A;
  array[2] int<lower=0> labels;
}
transformed data {
  int J = sum(labels);
}
parameters {
  real scalar;
  matrix[N, 0] empty_columns;
  matrix[0, N] empty_rows;
  array[0] matrix[N, 2] empty_array;
  matrix[N, 2] dense;
  simplex[K] weights;
  corr_matrix[K] corr;
  array[0] corr_matrix[K] empty_corrs;
}
transformed parameters {
  matrix[J, 0] derived_empty;
  tuple(matrix[N, 0], tuple(real, vector[K])) nested;
  array[A] tuple(matrix[N, 0], tuple(real, vector[K])) tuples;
  reject("metadata must not evaluate transformed parameters");
}
model {
  reject("metadata must not evaluate the density");
}
generated quantities {
  real result;
  reject("metadata must not evaluate generated quantities");
}
