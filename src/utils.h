#ifndef _UTILS_H
#define _UTILS_H

#include <stdio.h>
#include <stdlib.h>

#ifndef NDEBUG
#define ASSERT(expr, ...)                                                              \
  do {                                                                                 \
    if (!(expr)) {                                                                     \
      fprintf(stderr, "Assertion failed: (%s), function %s, file %s, line %d.\n",      \
              #expr, __func__, __FILE__, __LINE__);                                    \
      fprintf(stderr, "" __VA_ARGS__);                                                 \
      abort();                                                                         \
    }                                                                                  \
  } while (0);
#else
#define ASSERT(expr, ...) ((void)0)
#endif

#endif // _UTILS_H
