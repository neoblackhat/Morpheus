CC := gcc
CFLAGS := -O3 -march=native -Wall -Wextra -shared -fPIC
SRC := engine.c

ifeq ($(OS),Windows_NT)
    TARGET := morpheus.dll
    LDFLAGS := -fopenmp
    RM := del /Q
else
    UNAME_S := $(shell uname -s)
    ifeq ($(UNAME_S),Darwin)
        TARGET := libmorpheus.dylib
        LDFLAGS := $(shell $(CC) -fopenmp -E -x c /dev/null >/dev/null 2>&1 && echo "-fopenmp" || echo "")
    else
        TARGET := libmorpheus.so
        LDFLAGS := -fopenmp
    endif
    RM := rm -f
endif

.PHONY: all clean test-dna test-sleep sentinel api

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)
	@echo "[OK] Built $(TARGET) successfully."


test-dna: $(TARGET)
	python3 1_evolve_species.py
	python3 2_run_organism.py

test-sleep: $(TARGET)
	python3 read_with_sleep.py

sentinel: $(TARGET)
	python3 linux_sentinel.py

clean:
	$(RM) $(TARGET) *.mrph *.dna
