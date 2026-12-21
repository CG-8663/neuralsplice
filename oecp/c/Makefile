CC      ?= cc
AR      ?= ar
CFLAGS  ?= -std=c99 -O2 -Wall -Wextra -Werror -pedantic
POSIX_FLAGS := -D_POSIX_C_SOURCE=200809L

.PHONY: all test clean

all: liboecp.a test_oecp

oecp.o: oecp.c oecp.h
	$(CC) $(CFLAGS) -fPIC -c -o $@ $<

oecp_shm.o: oecp_shm.c oecp_shm.h oecp.h
	$(CC) $(CFLAGS) $(POSIX_FLAGS) -fPIC -c -o $@ $<

liboecp.a: oecp.o oecp_shm.o
	$(AR) rcs $@ $^

test_oecp: test_oecp.c oecp.o oecp_shm.o oecp.h oecp_shm.h
	$(CC) $(CFLAGS) $(POSIX_FLAGS) -o $@ test_oecp.c oecp.o oecp_shm.o

test: test_oecp
	./test_oecp

clean:
	rm -f oecp.o oecp_shm.o liboecp.a liboecp.so test_oecp
