#include "mat/mat.h"
#include "plt/plt.h"
#include "rng/rng.h"
#include "utils.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define BYTE 8
#define MAX_DIMS 4

#define DEBUG 1

uint8_t *read_idx(char *filename, size_t *dim_count, size_t *dims) {
  // Read the data
  FILE *fp = fopen(filename, "rb");
  if (fp == NULL) {
    perror("Could not fopen()");
  }

  // Header: Magic number -> 1 integer -> 32 bits -> 4 bytes
  uint8_t magic[4];
  fread(magic, sizeof *magic, 4, fp);
  if (magic[0] != 0 || magic[1] != 0) {
    fprintf(stderr, "First two bytes are not zero!\n");
    exit(1);
  }

  // Read in the dimensions
  *dim_count = magic[3];
  uint32_t dims_msb[*dim_count];
  size_t dims_read = fread(dims_msb, sizeof *dims_msb, *dim_count, fp);
#if DEBUG
  printf("number of dimensions: %zu\n", *dim_count);
  printf("dims read: %zu\n", dims_read);
#else
  (void)bytes_read;
  (void)dims_read;
#endif
  size_t buf_len = 1;
  for (size_t i = 0; i < *dim_count; ++i) {
    uint8_t *bytes = (uint8_t *)&dims_msb[i];

    dims[i] = 0;
    dims[i] |= bytes[0] << 3 * BYTE;
    dims[i] |= bytes[1] << 2 * BYTE;
    dims[i] |= bytes[2] << 1 * BYTE;
    dims[i] |= bytes[3] << 0 * BYTE;

    buf_len *= dims[i];

#if DEBUG
    printf("dim[%zu]: %zu\n", i, dims[i]);
#endif
  }

  // Read data
  uint8_t *buf = malloc(buf_len * sizeof *buf);
  size_t buf_bytes_read = fread(buf, sizeof *buf, buf_len, fp);
#if DEBUG
  printf("read %zu buffer bytes\n", buf_bytes_read);
#else
  (void)buf_bytes_read;
#endif

  fclose(fp);

  return buf;
}

float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
void sigmoid_backwards(Mat z, Mat a, Mat da) {
  for (size_t i = 0; i < z.rows; ++i) {
    for (size_t j = 0; j < z.cols; ++j) {
      float a_ij = a.data[i * a.rstr + j * a.cstr];
      float da_ij = da.data[i * da.rstr + j * da.cstr];
      z.data[i * z.rstr + j * z.cstr] = da_ij * a_ij * (1.0f - a_ij);
    }
  }
}

void softmax(Mat a, Mat z) {
  ASSERT(a.rows == z.rows, "a.rows: %u, z.rows: %u", a.rows, z.rows);
  ASSERT(a.cols == z.cols, "a.cols: %u, z.cols: %u", a.cols, z.cols);

  for (size_t i = 0; i < a.rows; ++i) {
    float *a_i = a.data + i * a.rstr;
    float *z_i = z.data + i * z.rstr;

    // Get the max
    float max_z = z_i[0];
    for (size_t j = 1; j < a.cols; ++j) {
      if (z_i[j * z.cstr] > max_z) {
        max_z = z_i[j * z.cstr];
      }
    }

    // Calculate the exponent
    float sum = 0.0f;
    for (size_t j = 0; j < z.cols; ++j) {
      a_i[j * a.cstr] = expf(z_i[j * z.cstr] - max_z);
      sum += a_i[j * a.cstr];
    }

    // Normalize
    float fac = 1.0f / sum;
    for (size_t j = 0; j < z.cols; ++j) {
      a_i[j * a.cstr] *= fac;
    }
  }
}

float log_loss(Mat a, Mat y) {
  ASSERT(a.rows == y.rows, "a.rows: %u, y.rows %u\n", a.rows, y.rows);
  ASSERT(a.cols == y.cols, "a.cols: %u, y.cols %u\n", a.cols, y.cols);

  float result = 0.0f;

  for (size_t i = 0; i < a.rows * a.cols; ++i) {
    float ai = a.data[i];
    float yi = y.data[i];
    result += -yi * logf(ai) - (1.0f - yi) * logf(1.0f - ai);
  }

  return result;
}

float cross_entr_loss(Mat a, Mat y) {
  ASSERT(a.rows == y.rows, "a.rows: %u, y.rows %u\n", a.rows, y.rows);
  ASSERT(a.cols == y.cols, "a.cols: %u, y.cols %u\n", a.cols, y.cols);

  float result = 0.0f;

  for (size_t i = 0; i < a.rows * a.cols; ++i) {
    float ai = a.data[i];
    float yi = y.data[i];
    result += -yi * logf(ai);
  }

  return result;
}

Mat mat_alloc(size_t rows, size_t cols) {
  float *data = malloc(rows * cols * sizeof *data);
  Mat m = mat_new(rows, cols, data);
  return m;
}

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000u * 1000u * 1000u + (uint64_t)ts.tv_nsec;
}

int main(void) {
  puts("MNIST");

  size_t xs_dim_count, xs_dims[MAX_DIMS];
  uint8_t *xs_buf = read_idx("data/train-images-idx3-ubyte", &xs_dim_count, xs_dims);
  size_t ys_dim_count, ys_dims[MAX_DIMS];
  uint8_t *ys_buf = read_idx("data/train-labels-idx1-ubyte", &ys_dim_count, ys_dims);

  // DEBUG write an image
#if DEBUG
  size_t img_ix = 4;
  size_t img_size = xs_dims[1] * xs_dims[2];
  FILE *img_fp = fopen("digit.pgm", "w");
  fprintf(img_fp, "P5\n");
  fprintf(img_fp, "%zu %zu\n", xs_dims[1], xs_dims[2]);
  fprintf(img_fp, "%u\n", (uint32_t)(1 << BYTE) - 1);
  size_t pixels_written = fwrite(xs_buf + img_size * img_ix, 1, img_size, img_fp);
  printf("wrote %zu pixels\n", pixels_written);
  fclose(img_fp);

  // DEBUG print label
  printf("label: %u\n", ys_buf[img_ix]);
#endif

  // Convert the data
  Mat xs = mat_alloc(xs_dims[0], xs_dims[1] * xs_dims[2]);
  for (size_t i = 0; i < xs.rows * xs.cols; ++i) {
    xs.data[i] = xs_buf[i] / 255.0f;
  }

  // Figure out the number of labels
  size_t min = ys_buf[0], max = ys_buf[0];
  for (size_t i = 0; i < ys_dims[0]; ++i) {
    if (ys_buf[i] < min) {
      min = ys_buf[i];
    }
    if (ys_buf[i] > max) {
      max = ys_buf[i];
    }
  }
  size_t label_count = max - min + 1;
  Mat ys = mat_alloc(ys_dims[0], label_count);
  mat_set(ys, 0.0f);
  for (size_t i = 0; i < ys.rows; ++i) {
    size_t j = ys_buf[i];
    ys.data[i * ys.rstr + j * ys.cstr] = 1.0f;
  }

#if DEBUG
  Mat img = mat_new(xs_dims[1], xs_dims[2], xs.data + img_ix * img_size);
  plt_mat_heat(img);
  printf("label: %u\n", ys_buf[img_ix]);
  printf("one-hot: [");
  for (size_t i = 0; i < ys.cols; ++i) {
    printf(" %.0f", ys.data[img_ix * ys.rstr + i * ys.cstr]);
  }
  printf(" ]\n");
  printf("           0 1 2 3 4 5 6 7 8 9\n");

#endif

  // DEFINE NETWORK ARCHITECTURE
#define HIDDEN_SIZE 64
#define BATCH_LEN 50
#define BIAS 1

  size_t lay[3] = {xs.cols, HIDDEN_SIZE, ys.cols};

  // CREATE MATRICES
  Mat a0 = mat_alloc(BATCH_LEN, lay[0] + BIAS);
  Mat w0 = mat_alloc(lay[0] + BIAS, lay[1]);
  Mat dw0 = mat_alloc(lay[0] + BIAS, lay[1]);
  Mat z0 = mat_alloc(BATCH_LEN, lay[1]);
  Mat dz0 = mat_alloc(BATCH_LEN, lay[1]);

  Mat a1 = mat_alloc(BATCH_LEN, lay[1] + BIAS);
  Mat da1 = mat_alloc(BATCH_LEN, lay[1]);
  Mat w1 = mat_alloc(lay[1] + BIAS, lay[2]);
  Mat dw1 = mat_alloc(lay[1] + BIAS, lay[2]);
  Mat z1 = mat_alloc(BATCH_LEN, lay[2]);
  Mat dz1 = mat_alloc(BATCH_LEN, lay[2]);

  Mat a2 = mat_alloc(BATCH_LEN, lay[2]);
  Mat y_batch = mat_alloc(BATCH_LEN, lay[2]);

  // RANDOM INIT WEIGHTS
  mat_gen(w0, rng_norm);
  mat_scale(w0, 1.0f / sqrtf(w0.rows));
  mat_gen(w1, rng_norm);
  mat_scale(w1, 1.0f / sqrtf(w1.rows));

  // SET BIAS NEURONS
  mat_set(a0, 1.0f);
  mat_set(a1, 1.0f);

  // Training loop (forward + backward)
#define EPOCHS 5000
#define PRINTS 50

  float alpha = 0.03;
  uint64_t start_ns = now_ns();
  for (size_t epoch = 0; epoch < EPOCHS; ++epoch) {

    // PICK A RANDOM BATCH
    for (size_t i = 0; i < BATCH_LEN; ++i) {
      size_t train_ix = rng_u() % xs.rows;

      float *xs_row = xs.data + train_ix * xs.rstr;
      float *ys_row = ys.data + train_ix * ys.rstr;

      float *a0_row = a0.data + i * a0.rstr;
      float *yt_row = y_batch.data + i * y_batch.rstr;

      for (size_t j = 0; j < xs.cols; ++j) {
        a0_row[j * a0.cstr] = xs_row[j * xs.cstr];
      }
      for (size_t j = 0; j < ys.cols; ++j) {
        yt_row[j * ys.cstr] = ys_row[j * ys.cstr];
      }
    }

    // FORWARD PASS
    mat_mul(z0, a0, w0);
    mat_fun(a1, z0, sigmoid); // Hidden layer
    mat_mul(z1, a1, w1);
    softmax(a2, z1); // Output layer

    if (PRINTS > EPOCHS || epoch % (EPOCHS / PRINTS) == 0) {
      float loss = cross_entr_loss(a2, y_batch);
      printf("loss: %.3f\n", loss);
    }

    // BACKPROP
    mat_sub(dz1, a2, y_batch); // Output layer
    mat_mul(dw1, mat_transp(a1), dz1);
    w1.rows -= BIAS;
    mat_mul(da1, dz1, mat_transp(w1));
    sigmoid_backwards(dz0, a1, da1); // Hidden layer
    mat_mul(dw0, mat_transp(a0), dz0);
    w1.rows += BIAS;

    // GRADIENT DESCENT (update the weights)
    for (size_t i = 0; i < w0.rows * w0.cols; ++i) {
      w0.data[i] -= alpha * dw0.data[i];
    }
    for (size_t i = 0; i < w1.rows * w1.cols; ++i) {
      w1.data[i] -= alpha * dw1.data[i];
    }
  }
  uint64_t dur_ns = now_ns() - start_ns;
  double dur_s = dur_ns * 1e-9;

  // DEBUG
  Mat batch_img = mat_new(28, 28, a0.data);
  plt_mat_heat(batch_img);
  printf("output: [");
  for (size_t i = 0; i < a2.cols; ++i) {
    printf(" %.1f", a2.data[i * ys.cstr]);
  }
  printf(" ]\n");
  printf("target: [");
  for (size_t i = 0; i < y_batch.cols; ++i) {
    printf(" %.1f", y_batch.data[i * ys.cstr]);
  }
  printf(" ]\n");
  printf("          0   1   2   3   4   5   6   7   8   9\n");

  // DEBUG WEIGHTS
  Mat w_img = mat_new(xs_dims[1], xs_dims[2], w0.data);
  w_img.rstr = w0.rstr * xs_dims[2];
  w_img.cstr = w0.rstr;
  for (size_t i = 0; i < lay[1]; ++i) {
    w_img.data = w0.data + i;
    plt_mat_heat(w_img);
    printf("\n");
  }

  // TEST
  size_t xs_test_dim_count, xs_test_dims[MAX_DIMS];
  uint8_t *xs_test_buf =
      read_idx("data/t10k-images-idx3-ubyte", &xs_test_dim_count, xs_test_dims);
  size_t ys_test_dim_count, ys_test_dims[MAX_DIMS];
  uint8_t *ys_test_buf =
      read_idx("data/t10k-labels-idx1-ubyte", &ys_test_dim_count, ys_test_dims);

  Mat xs_test = mat_alloc(xs_test_dims[0], xs_test_dims[1] * xs_test_dims[2]);
  for (size_t i = 0; i < xs_test.rows * xs_test.cols; ++i) {
    xs_test.data[i] = xs_test_buf[i] / 255.0f;
  }
  Mat xs_test_batch = mat_new(BATCH_LEN, xs_test.cols, xs_test.data);
  size_t correct_count = 0;
  for (size_t b = 0; b < xs_test_dims[0] / BATCH_LEN; ++b) {
    // Forward pass of the whole batch
    xs_test_batch.data = xs_test.data + b * BATCH_LEN * xs_test.rstr;
    mat_cpy(a0, xs_test_batch);
    mat_mul(z0, a0, w0);
    mat_fun(a1, z0, sigmoid); // Hidden layer
    mat_mul(z1, a1, w1);
    softmax(a2, z1); // Output layer

    // Check all the answers row by row
    for (size_t i = 0; i < BATCH_LEN; i++) {

      // Get the max from the output layer
      uint8_t max_arg = 0;
      float max_val = a2.data[i * a2.rstr];
      for (size_t j = 0; j < a2.cols; ++j) {
        float val = a2.data[i * a2.rstr + j * a2.cstr];
        if (val > max_val) {
          max_val = val;
          max_arg = j;
        }
      }

      // Check with the test label
      uint8_t label = ys_test_buf[b * BATCH_LEN + i];
      if (max_arg == label) {
        correct_count++;
      } else {
        Mat test_img = mat_new(28, 28, a0.data + i * a0.rstr);
        plt_mat_heat(test_img);
        printf("thought: %u but is: %u\n\n", max_arg, label);
      }
    }
  }
  float score = (float)correct_count / xs_test.rows;
  printf("score: %.2f%% (%zu correct)\n", score * 100.0f, correct_count);
  printf("training time: %.3fs\n", dur_s);

  printf("DONE\n");
  return 0;
}
