MAIN = mnist
SRC = src
OBJ = obj
BIN = bin
DATA = data

CFLAGS = -std=c99 -Wall -Wextra -pedantic -I$(SRC) -O2
CFLAGS += -D_POSIX_C_SOURCE=199309L # Make clock_gettime work
LDFLAGS =
LDLIBS =

EXE = $(BIN)/$(MAIN)

BIN_SRCS = $(wildcard $(SRC)/*.c)
LIB_SRCS = $(wildcard $(SRC)/*/*.c)
ALL_SRCS = $(BIN_SRCS) $(LIB_SRCS)

LIB_OBJS = $(patsubst $(SRC)/%.c,$(OBJ)/%.o,$(LIB_SRCS))
BIN_OBJS = $(patsubst $(SRC)/%.c,$(OBJ)/%.o,$(BIN_SRCS))
BINS = $(patsubst $(SRC)/%.c,$(BIN)/%,$(BIN_SRCS))
DEPS = $(patsubst $(SRC)/%.c,$(OBJ)/%.d,$(ALL_SRCS))

all: $(BINS) $(DATA)

$(DATA): download-mnist.sh
	@./download-mnist.sh $(DATA)

$(BIN)/%: $(OBJ)/%.o $(LIB_OBJS)
	@mkdir -p $(@D)
	$(CC) $(LDFLAGS) $^ $(LDLIBS) -o $@

$(OBJ)/%.o: $(SRC)/%.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $< -c -MMD -o $@

compile_flags.txt: Makefile
	@printf "%s\n" $(CFLAGS) > $@

run: $(EXE) $(DATA)
	@$(EXE)

hot:
	@find $(SRC) -type f | entr -c make run

clean:
	@rm -rf $(BIN) $(OBJ)

clean-data:
	@rm -rf $(DATA)

-include $(DEPS)

.PHONY: all run hot clean clean-data
.SECONDARY: $(LIB_OBJS) $(BIN_OBJS)
